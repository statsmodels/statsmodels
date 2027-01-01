from statsmodels.compat.scipy import SP_LT_116

import re
import warnings

import numpy as np
from numpy.testing import assert_equal
import pandas as pd
import pytest

from statsmodels.iolib.summary2 import summary_col
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant


def _rstrip_txt(txt):
    return "\n".join([line.rstrip() for line in txt.split("\n")])


def _two_table_summary(float_format_first, float_format_second):
    from statsmodels.iolib.summary2 import Summary

    smry = Summary()
    smry.add_df(pd.DataFrame({"a": [1.23456]}), float_format=float_format_first)
    smry.add_df(pd.DataFrame({"b": [7.89012]}), float_format=float_format_second)
    return smry


@pytest.mark.parametrize(
    "first, second, cells",
    [
        ("%.4f", "%.1f", ("1.2346", "7.9")),
        ("%.1f", "%.4f", ("1.2", "7.8901")),
        ("%.2f", "%.3f", ("1.23", "7.890")),
    ],
)
def test_summary_float_format_per_table(first, second, cells):
    # each table is formatted with the float_format given to add_df
    smry = _two_table_summary(first, second)
    first_cell, second_cell = cells
    lines = smry.as_text().split("\n")
    assert lines[4].split() == ["0", first_cell]
    assert lines[8].split() == ["0", second_cell]
    html = smry.as_html()
    assert f"<td>{first_cell}</td>" in html
    assert f"<td>{second_cell}</td>" in html
    latex = smry.as_latex()
    assert f"0 & {first_cell}" in latex
    assert f"0 & {second_cell}" in latex


@pytest.mark.parametrize("float_format", ["%.2f", "%.6f"])
def test_summary2_float_format_params_table(float_format):
    # add_base (used by OLS.summary2) formats the parameter table with its
    # float_format, whatever the format of the model information table
    rng = np.random.default_rng(20261130)
    x = pd.DataFrame(rng.standard_normal((40, 2)), columns=["x1", "x2"])
    y = pd.Series(1 + x["x1"] + rng.standard_normal(40), name="y")
    res = OLS(y, add_constant(x)).fit()
    lines = res.summary2(float_format=float_format).as_text().split("\n")
    cells = next(line for line in lines if line.startswith("x1")).split()
    expected = [float_format % v for v in (
        res.params["x1"], res.bse["x1"], res.tvalues["x1"],
        res.pvalues["x1"], *res.conf_int().loc["x1"])]
    assert cells[1:] == expected

class TestSummaryLatex:

    def test_summarycol(self):
        # Test for latex output of summary_col object
        desired = r"""
\begin{table}
\caption{}
\label{}
\begin{center}
\begin{tabular}{lll}
\hline
               & y I      & y II      \\
\hline
const          & 7.7500   & 12.4231   \\
               & (1.1058) & (3.1872)  \\
x1             & -0.7500  & -1.5769   \\
               & (0.2368) & (0.6826)  \\
R-squared      & 0.7697   & 0.6401    \\
R-squared Adj. & 0.6930   & 0.5202    \\
\hline
\end{tabular}
\end{center}
\end{table}
\bigskip
Standard errors in parentheses.
"""
        x = [1, 5, 7, 3, 5]
        x = add_constant(x)
        y1 = [6, 4, 2, 7, 4]
        y2 = [8, 5, 0, 12, 4]
        reg1 = OLS(y1, x).fit()
        reg2 = OLS(y2, x).fit()
        actual = summary_col([reg1, reg2]).as_latex()
        actual = f"\n{actual}\n"
        assert_equal(desired, actual)

    def test_summarycol_float_format(self):
        # Test for latex output of summary_col object. Two decimals: the
        # parameters of y I are exactly 7.75 and -0.75, which one decimal
        # rounds up or down depending on the rounding error of the fit.
        desired = r"""
============================
                y I    y II
----------------------------
const          7.75   12.42
               (1.11) (3.19)
x1             -0.75  -1.58
               (0.24) (0.68)
R-squared      0.77   0.64
R-squared Adj. 0.69   0.52
============================
Standard errors in
parentheses.
"""
        x = [1, 5, 7, 3, 5]
        x = add_constant(x)
        y1 = [6, 4, 2, 7, 4]
        y2 = [8, 5, 0, 12, 4]
        reg1 = OLS(y1, x).fit()
        reg2 = OLS(y2, x).fit()
        actual = summary_col([reg1, reg2], float_format="%0.2f").as_text()
        actual = f"{actual}\n"

        starred = summary_col([reg1, reg2], stars=True, float_format="%0.2f")
        assert "7.75***" in str(starred)
        assert "12.42**" in str(starred)
        assert "12.42***" not in str(starred)

        assert_equal(_rstrip_txt(actual), desired)

    def test_summarycol_drop_omitted(self):
        # gh-3702
        x = [1, 5, 7, 3, 5]
        x = add_constant(x)
        x2 = np.concatenate([x, np.array([[3], [9], [-1], [4], [0]])], 1)
        y1 = [6, 4, 2, 7, 4]
        y2 = [8, 5, 0, 12, 4]
        reg1 = OLS(y1, x).fit()
        reg2 = OLS(y2, x2).fit()
        actual = summary_col(
            [reg1, reg2], regressor_order=["const", "x1"], drop_omitted=True
        )
        assert "x2" not in str(actual)
        actual = summary_col([reg1, reg2], regressor_order=["x1"], drop_omitted=False)
        assert "const" in str(actual)
        assert "x2" in str(actual)

    def test_summary_col_ordering_preserved(self):
        # gh-3767
        x = [1, 5, 7, 3, 5]
        x = add_constant(x)
        x2 = np.concatenate([x, np.array([[3], [9], [-1], [4], [0]])], 1)
        x2 = pd.DataFrame(x2, columns=["const", "b", "a"])
        y1 = [6, 4, 2, 7, 4]
        y2 = [8, 5, 0, 12, 4]
        reg1 = OLS(y1, x2).fit()
        reg2 = OLS(y2, x2).fit()

        info_dict = {
            "R2": lambda x: f"{int(x.rsquared):.3f}",
            "N": lambda x: f"{int(x.nobs):d}",
        }
        original = actual = summary_col([reg1, reg2], float_format="%0.4f")
        actual = summary_col(
            [reg1, reg2],
            regressor_order=["a", "b"],
            float_format="%0.4f",
            info_dict=info_dict,
        )
        variables = ("const", "b", "a")
        for line in str(original).split("\n"):
            for variable in variables:
                if line.startswith(variable):
                    assert line in str(actual)

    def test__repr_latex_(self):
        desired = r"""
\begin{table}
\caption{}
\label{}
\begin{center}
\begin{tabular}{lll}
\hline
               & y I      & y II      \\
\hline
const          & 7.7500   & 12.4231   \\
               & (1.1058) & (3.1872)  \\
x1             & -0.7500  & -1.5769   \\
               & (0.2368) & (0.6826)  \\
R-squared      & 0.7697   & 0.6401    \\
R-squared Adj. & 0.6930   & 0.5202    \\
\hline
\end{tabular}
\end{center}
\end{table}
\bigskip
Standard errors in parentheses.
"""
        x = [1, 5, 7, 3, 5]
        x = add_constant(x)
        y1 = [6, 4, 2, 7, 4]
        y2 = [8, 5, 0, 12, 4]
        reg1 = OLS(y1, x).fit()
        reg2 = OLS(y2, x).fit()

        actual = summary_col([reg1, reg2])._repr_latex_()
        actual = f"\n{actual}\n"
        assert_equal(actual, desired)

    def test_OLSsummary(self):
        # Test that latex output of regular OLS output still contains
        # multiple tables

        x = [1, 5, 7, 3, 5]
        x = add_constant(x)
        y1 = [6, 4, 2, 7, 4]
        reg1 = OLS(y1, x).fit()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            actual = reg1.summary().as_latex()
        string_to_find = r"""\end{tabular}
\begin{tabular}"""
        result = string_to_find in actual
        assert result is True

    def test_summarycol_fixed_effects(self):
        desired1 = r"""
======================================
               model_0 model_1 model_2
--------------------------------------
Intercept      1.35    1.32    1.48
               (0.19)  (0.42)  (0.73)
yrs_married    -0.03   -0.02   -0.02
               (0.00)  (0.00)  (0.00)
educ           -0.03   -0.02   -0.02
               (0.01)  (0.02)  (0.02)
occupation FE          Yes     Yes
religious FE           Yes     Yes
R-squared      0.01    0.02    0.03
R-squared Adj. 0.01    0.02    0.02
======================================
Standard errors in parentheses."""

        desired2 = r"""
========================================
                     mod0   mod1   mod2
----------------------------------------
Intercept           1.35   1.32   1.48
                    (0.19) (0.42) (0.73)
yrs_married         -0.03  -0.02  -0.02
                    (0.00) (0.00) (0.00)
educ                -0.03  -0.02  -0.02
                    (0.01) (0.02) (0.02)
C(religious)[T.2.0]        -0.46  -0.86
                           (0.08) (0.87)
C(religious)[T.3.0]        -0.66  -0.71
                           (0.08) (1.13)
C(religious)[T.4.0]        -0.91  -0.92
                           (0.11) (1.03)
occupation FE              Yes    Yes
R-squared           0.01   0.02   0.03
R-squared Adj.      0.01   0.02   0.02
========================================
Standard errors in parentheses."""

        from statsmodels.datasets.fair import load_pandas

        df_fair = load_pandas().data

        res0 = OLS.from_formula("affairs ~ yrs_married + educ", df_fair).fit()
        form1 = "affairs ~ yrs_married + educ + C(occupation) + C(religious)"
        res1 = OLS.from_formula(form1, df_fair).fit()
        form2 = "affairs ~ yrs_married + educ + C(occupation) : C(religious)"
        res2 = OLS.from_formula(form2, df_fair).fit()

        regressions = [res0, res1, res2]
        summary1 = summary_col(
            regressions,
            model_names=[f"model_{i}" for i, _ in enumerate(regressions)],
            fixed_effects=["occupation", "religious"],
            float_format="%0.2f",
        )

        assert_equal(_rstrip_txt(summary1.as_text()), desired1)

        summary2 = summary_col(
            regressions,
            model_names=[f"mod{i}" for i, _ in enumerate(regressions)],
            fixed_effects=["occupation"],
            float_format="%0.2f",
        )

        assert_equal(_rstrip_txt(summary2.as_text()), desired2)


@pytest.mark.parametrize("true, false", [(True, False), (np.True_, np.False_)])
def test_summary_add_dict_bool_values(true, false):
    from statsmodels.iolib.summary2 import Summary

    # a float format must not turn True into 1.0000
    smry = Summary()
    smry.add_dict({"Converged:": true, "Failed:": false, "Value:": 1.5})
    expected = [["Converged:", "True", "Value:", "1.5000"],
                ["Failed:", "False", "", ""]]
    assert smry.tables[0].values.tolist() == expected


def test_logit_summary2_converged():
    from statsmodels.discrete.discrete_model import Logit

    rng = np.random.default_rng(20261130)
    x = add_constant(pd.DataFrame(rng.standard_normal((60, 2)),
                                  columns=["x1", "x2"]))
    z = pd.Series((x["x1"] + rng.logistic(size=60) > 0).astype(int), name="z")
    res = Logit(z, x).fit(disp=0)
    assert res.mle_retvals["converged"]
    line = next(line for line in res.summary2().as_text().split("\n")
                if line.startswith("Converged:"))
    assert line.split()[1] == "True"

@pytest.mark.parametrize("dtype", [int, np.int64, np.int32, np.uint8])
def test_summary_add_dict_int_values(dtype):
    from statsmodels.iolib.summary2 import Summary

    # a float format must not turn 5 into 5.0000, floats are still formatted
    smry = Summary()
    smry.add_dict({"Count:": dtype(5), "Value:": 2.5, "Other:": dtype(12)})
    expected = [["Count:", "5", "Other:", "12"],
                ["Value:", "2.5000", "", ""]]
    assert smry.tables[0].values.tolist() == expected


def test_summary_add_array_integers_as_integers():
    from statsmodels.iolib.summary2 import Summary

    # integers are integers in every cell, floats use the float format
    smry = Summary()
    smry.add_array(np.array([[1, 2], [3, 4]]), float_format="%.2f")
    smry.add_array(np.array([[1.0, 2.5]]), float_format="%.2f")
    lines = smry.as_text().split("\n")
    assert [line.split() for line in lines[2:4]] == [["1", "2"], ["3", "4"]]
    assert lines[5].split() == ["1.00", "2.50"]


def test_summary_add_df_integer_column_and_object_column():
    from statsmodels.iolib.summary2 import Summary

    # a column of Python ints and floats in object dtype is formatted by
    # value, not by column
    frame = pd.DataFrame({"n": np.array([9, 4.5, np.int64(7)], dtype=object)})
    smry = Summary()
    smry.add_df(frame, index=False)
    cells = [line.split()[0] for line in smry.as_text().split("\n")[4:7]]
    assert cells == ["9", "4.5000", "7"]


def test_logit_summary2_iterations():
    from statsmodels.discrete.discrete_model import Logit

    rng = np.random.default_rng(20261130)
    x = add_constant(pd.DataFrame(rng.standard_normal((60, 2)),
                                  columns=["x1", "x2"]))
    z = pd.Series((x["x1"] + rng.logistic(size=60) > 0).astype(int), name="z")
    res = Logit(z, x).fit(disp=0)
    line = next(line for line in res.summary2().as_text().split("\n")
                if line.startswith("No. Iterations:"))
    assert line.split()[2] == str(res.mle_retvals["iterations"])

def test_ols_summary_rsquared_label():
    # Check that the "uncentered" label is correctly added after rsquared
    x = [1, 5, 7, 3, 5, 2, 5, 3]
    y = [6, 4, 2, 7, 4, 9, 10, 2]
    reg_with_constant = OLS(y, add_constant(x)).fit()
    r2_str = "R-squared:"
    if SP_LT_116:
        with pytest.warns(UserWarning, match=r"(.*)kurtosistest(.*)"):
            assert r2_str in str(reg_with_constant.summary2())
        with pytest.warns(UserWarning, match=r"(.*)kurtosistest(.*)"):
            assert r2_str in str(reg_with_constant.summary())
    else:
        assert r2_str in str(reg_with_constant.summary2())
        assert r2_str in str(reg_with_constant.summary())

    reg_without_constant = OLS(y, x, hasconst=False).fit()
    r2_str = "R-squared (uncentered):"
    if SP_LT_116:
        with pytest.warns(UserWarning, match=r"(.*)kurtosistest(.*)"):
            assert r2_str in str(reg_without_constant.summary2())
        with pytest.warns(UserWarning, match=r"(.*)kurtosistest(.*)"):
            assert r2_str in str(reg_without_constant.summary())
    else:
        assert r2_str in str(reg_without_constant.summary2())
        assert r2_str in str(reg_without_constant.summary())


@pytest.fixture(scope="module")
def models_data():
    # One design shared by OLS (continuous y), Logit and GLM (binary z)
    rng = np.random.default_rng(20261130)
    x = pd.DataFrame(rng.standard_normal((60, 2)), columns=["x1", "x2"])
    y = pd.Series(1 + x["x1"] - 0.5 * x["x2"] + rng.standard_normal(60),
                  name="y")
    z = pd.Series((x["x1"] + rng.logistic(size=60) > 0).astype(int), name="z")
    return y, z, add_constant(x)


@pytest.fixture(scope="module")
def ols_res(models_data):
    y, _, exog = models_data
    return OLS(y, exog).fit()


@pytest.fixture(scope="module")
def logit_res(models_data):
    from statsmodels.discrete.discrete_model import Logit

    _, z, exog = models_data
    return Logit(z, exog).fit(disp=0)


@pytest.fixture(scope="module")
def glm_res(models_data):
    from statsmodels.genmod.families import Binomial
    from statsmodels.genmod.generalized_linear_model import GLM

    _, z, exog = models_data
    return GLM(z, exog, family=Binomial()).fit()


@pytest.fixture
def small_summary():
    from statsmodels.iolib.summary2 import Summary

    smry = Summary()
    frame = pd.DataFrame({"a": [1.0, 2.5], "b": ["u", "v"]},
                         index=["r1", "r2"])
    smry.add_df(frame)
    return smry


def test_summary_add_dict_pads_last_column():
    from statsmodels.iolib.summary2 import Summary

    # 3 entries in 2 columns: the second column is padded with a blank pair
    smry = Summary()
    smry.add_dict({"a": 1.5, "b": "x", "c": 3.0}, ncols=2)
    expected = [["a", "1.5000", "c", "3.0000"],
                ["b", "x", "", ""]]
    assert smry.tables[0].values.tolist() == expected

    # 4 entries in 3 columns: two blank pairs are needed
    smry = Summary()
    smry.add_dict({"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}, ncols=3)
    expected = [["a", "1.0000", "c", "3.0000", "", ""],
                ["b", "2.0000", "d", "4.0000", "", ""]]
    assert smry.tables[0].values.tolist() == expected


def test_summary_add_dict_no_padding():
    from statsmodels.iolib.summary2 import Summary

    smry = Summary()
    smry.add_dict({"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}, ncols=2)
    expected = [["a", "1.0000", "c", "3.0000"],
                ["b", "2.0000", "d", "4.0000"]]
    assert smry.tables[0].values.tolist() == expected


def test_summary_add_title_string_wins(ols_res):
    from statsmodels.iolib.summary2 import Summary

    smry = Summary()
    smry.add_title(title="My title", results=ols_res)
    assert smry.title == "My title"


@pytest.mark.parametrize(
    "res_name, expected",
    [
        ("ols_res", "Results: Ordinary least squares"),
        ("glm_res", "Results: Generalized linear model"),
        # not in the table of known model names: the class name is used
        ("logit_res", "Results: Logit"),
    ],
)
def test_summary_add_title_from_results(request, res_name, expected):
    from statsmodels.iolib.summary2 import Summary

    smry = Summary()
    smry.add_title(results=request.getfixturevalue(res_name))
    assert smry.title == expected


def test_summary_add_title_empty():
    from statsmodels.iolib.summary2 import Summary

    smry = Summary()
    assert smry.title is None
    smry.add_title()
    assert smry.title == ""


@pytest.mark.parametrize(
    "title, first_line",
    [
        # the table is 11 characters wide: a shorter title is centred, with
        # int(11 / 2 - len(title) / 2) leading spaces
        ("T", "     T"),
        ("Title", "   Title"),
        # a title as wide as, or wider than, the table is not padded
        ("A title wider than the table", "A title wider than the table"),
        ("Eleven char", "Eleven char"),
        (None, ""),
    ],
)
def test_summary_as_text_title(small_summary, title, first_line):
    if title is not None:
        small_summary.add_title(title)
    lines = small_summary.as_text().split("\n")
    assert lines[0] == first_line
    assert lines[1:] == [
        "===========",
        "     a    b",
        "-----------",
        "r1 1.0000 u",
        "r2 2.5000 v",
        "===========",
        "",
    ]


def test_summary_as_html(small_summary):
    small_summary.add_text("line one\nline two")
    html = small_summary.as_html()
    assert html == (
        '<table class="simpletable">\n'
        "<tr>\n"
        "   <td></td>     <th>a</th>   <th>b</th>\n"
        "</tr>\n"
        "<tr>\n"
        "  <th>r1</th> <td>1.0000</td> <td>u</td>\n"
        "</tr>\n"
        "<tr>\n"
        "  <th>r2</th> <td>2.5000</td> <td>v</td>\n"
        "</tr>\n"
        "</table><br/>\n"
        "line one<br/>\n"
        "line two"
    )
    assert small_summary._repr_html_() == html


def test_summary_as_html_two_tables_and_notes(small_summary):
    small_summary.add_array(np.array([[1.25, 2.5]]))
    small_summary.add_text("first")
    small_summary.add_text("second")
    html = small_summary.as_html()
    # one HTML table per added table, notes separated by line breaks
    assert html.count('<table class="simpletable">') == 2
    assert html.count("</table>") == 2
    assert "<td>1.2500</td>" in html
    assert "<td>2.5000</td>" in html
    assert html.endswith("<br/>\nfirst<br/>\nsecond")


def test_summary_as_latex_title_and_label(small_summary):
    small_summary.add_title("A title")
    small_summary.add_text("A note")
    latex = small_summary.as_latex(label="tab:one")
    lines = latex.split("\n")
    assert lines[:3] == ["\\begin{table}", "\\caption{A title}",
                         "\\label{tab:one}"]
    assert "\\bigskip" in lines
    assert lines[-1] == "A note"
    assert "r2 & 2.5000 & v  \\\\" in latex


def test_summary_as_latex_two_tables_not_merged(small_summary):
    small_summary.add_df(pd.DataFrame({"c": [3.0]}))
    latex = small_summary.as_latex()
    # a plain Summary keeps one tabular per table (only summary_col merges)
    assert latex.count("\\begin{tabular}") == 2
    assert latex.count("\\end{tabular}") == 2
    assert latex.count("\\caption{}") == 1


@pytest.mark.parametrize("alpha", [0.05, 0.1])
@pytest.mark.parametrize("use_t", [True, False])
def test_summary_params_columns_and_values(ols_res, alpha, use_t):
    from statsmodels.iolib.summary2 import summary_params

    tab = summary_params(ols_res, alpha=alpha, use_t=use_t)
    stat, pval = ("t", "P>|t|") if use_t else ("z", "P>|z|")
    lower, upper = {0.05: ("[0.025", "0.975]"), 0.1: ("[0.05", "0.95]")}[alpha]
    assert list(tab.columns) == ["Coef.", "Std.Err.", stat, pval, lower, upper]
    assert list(tab.index) == ["const", "x1", "x2"]
    ci = ols_res.conf_int(alpha).to_numpy()
    expected = np.column_stack([ols_res.params, ols_res.bse, ols_res.tvalues,
                                ols_res.pvalues, ci])
    np.testing.assert_allclose(tab.to_numpy(), expected, rtol=1e-12)


def test_summary_params_xname(ols_res):
    from statsmodels.iolib.summary2 import summary_params

    tab = summary_params(ols_res, xname=["a", "b", "c"])
    assert list(tab.index) == ["a", "b", "c"]
    # an empty list of names means the names of the model
    tab = summary_params(ols_res, xname=[])
    assert list(tab.index) == ["const", "x1", "x2"]


@pytest.mark.parametrize(
    "convert",
    [list, tuple, np.array, pd.Index, pd.Series],
    ids=["list", "tuple", "ndarray", "Index", "Series"],
)
def test_summary_params_xname_containers(ols_res, convert):
    from statsmodels.iolib.summary2 import summary_params

    tab = summary_params(ols_res, xname=convert(["a", "b", "c"]))
    assert list(tab.index) == ["a", "b", "c"]
    np.testing.assert_allclose(tab["Coef."], ols_res.params, rtol=1e-12)


@pytest.mark.parametrize("empty", [[], (), np.array([]), pd.Index([])])
def test_summary_params_xname_empty(ols_res, empty):
    from statsmodels.iolib.summary2 import summary_params

    tab = summary_params(ols_res, xname=empty)
    assert list(tab.index) == ["const", "x1", "x2"]


def test_summary_params_xname_wrong_length(ols_res):
    from statsmodels.iolib.summary2 import summary_params

    with pytest.raises(ValueError, match="Length mismatch"):
        summary_params(ols_res, xname=["a", "b"])
    with pytest.raises(ValueError, match="ndim"):
        summary_params(ols_res, xname=[["a", "b", "c"]])


@pytest.mark.parametrize("use_t", [True, np.True_, 1])
def test_summary_params_use_t_bool_like(ols_res, use_t):
    from statsmodels.iolib.summary2 import summary_params

    assert list(summary_params(ols_res, use_t=use_t).columns)[2:4] == [
        "t", "P>|t|"]


@pytest.mark.parametrize("use_t", [False, np.False_, 0])
def test_summary_params_use_t_not_bool_like(ols_res, use_t):
    from statsmodels.iolib.summary2 import summary_params

    assert list(summary_params(ols_res, use_t=use_t).columns)[2:4] == [
        "z", "P>|z|"]


def test_summary_params_use_t_deprecated_value(ols_res):
    from statsmodels.iolib.summary2 import summary_params

    # a string was converted with bool(): "False" is True. It still is
    with pytest.warns(FutureWarning, match="use_t"):
        tab = summary_params(ols_res, use_t="False")
    assert list(tab.columns)[2:4] == ["t", "P>|t|"]


def test_summary_params_alpha_type(ols_res):
    from statsmodels.iolib.summary2 import summary_params

    with pytest.raises(TypeError, match="alpha"):
        summary_params(ols_res, alpha="0.05")
    tab = summary_params(ols_res, alpha=np.float32(0.5))
    assert list(tab.columns)[-2:] == ["[0.25", "0.75]"]


@pytest.mark.parametrize("alpha", [0.0, 1.0, 1.5, -0.1])
def test_summary_params_alpha_out_of_range(alpha):
    from statsmodels.iolib.summary2 import summary_params

    # only the labels use alpha for a tuple: it ran, so it warns first
    values = np.array([1.0, 2.0])
    conf_int = np.array([[0.0, 2.0], [1.0, 3.0]])
    with pytest.warns(FutureWarning, match=r"interval \(0, 1\)"):
        tab = summary_params((None, values, values, values, values, conf_int),
                             xname=["p", "q"], alpha=alpha)
    assert list(tab.columns)[-2:] == [f"[{alpha / 2}", f"{1 - alpha / 2}]"]

@pytest.mark.parametrize(
    "name, value",
    [
        ("yname", None),
        ("yname", "outcome"),
        ("skip_header", True),
        ("skip_header", False),
        ("float_format", "%.2f"),
        ("float_format", None),
    ],
)
def test_summary_params_deprecated_unused_arguments(ols_res, name, value):
    from statsmodels.iolib.summary2 import summary_params

    expected = summary_params(ols_res)
    # passing one of the arguments warns, even with the old default
    with pytest.warns(FutureWarning, match=f"argument {name} of summary_params"):
        tab = summary_params(ols_res, **{name: value})
    # ... and it had, and has, no effect
    pd.testing.assert_frame_equal(tab, expected)

def test_summary_params_tuple():
    from statsmodels.iolib.summary2 import summary_params

    params = np.array([1.0, 2.0])
    bse = np.array([0.5, 0.5])
    tvalues = np.array([2.0, 4.0])
    pvalues = np.array([0.1, 0.01])
    conf_int = np.array([[0.0, 2.0], [1.0, 3.0]])
    tab = summary_params((None, params, bse, tvalues, pvalues, conf_int),
                         xname=["p", "q"])
    assert list(tab.index) == ["p", "q"]
    expected = [[1.0, 0.5, 2.0, 0.1, 0.0, 2.0],
                [2.0, 0.5, 4.0, 0.01, 1.0, 3.0]]
    np.testing.assert_allclose(tab.to_numpy(), expected, rtol=1e-12)


def test_summary_params_model_without_param_names():
    from statsmodels.imputation import mice
    from statsmodels.iolib.summary2 import summary_params

    # The model of a MICE result has no data.param_names: the names of
    # the exogenous variables are used
    rng = np.random.default_rng(3)
    df = pd.DataFrame(rng.standard_normal((60, 3)), columns=["a", "b", "c"])
    df.iloc[:6, 0] = np.nan
    imp = mice.MICEData(df, rng=7)
    res = mice.MICE("a ~ b + c", OLS, imp).fit(2, 2, use_t=False)
    tab = summary_params(res)
    assert list(tab.index) == ["Intercept", "b", "c"]
    expected = np.column_stack([res.params, res.bse, res.tvalues,
                                res.pvalues, res.conf_int(0.05)])
    np.testing.assert_allclose(tab.to_numpy(), expected, rtol=1e-12)


def _cell_after(frame, label):
    # The model information table holds label/value pairs side by side
    row, col = np.argwhere(frame.to_numpy() == label)[0]
    return frame.iloc[row, col + 1]


@pytest.mark.parametrize("xname", [None, ["i", "j", "k"]])
@pytest.mark.parametrize("yname", [None, "outcome"])
def test_summary_add_base(ols_res, xname, yname):
    from statsmodels.iolib.summary2 import Summary

    smry = Summary()
    smry.add_base(ols_res, alpha=0.1, float_format="%.2f", xname=xname,
                  yname=yname)
    info, params = smry.tables
    assert smry.title == "Results: Ordinary least squares"
    assert smry.settings[1]["float_format"] == "%.2f"
    dependent = _cell_after(info, "Dependent Variable:")
    assert dependent == ("y" if yname is None else yname)
    assert _cell_after(info, "No. Observations:") == "60"
    assert list(params.index) == (["const", "x1", "x2"] if xname is None
                                  else xname)
    assert list(params.columns)[-2:] == ["[0.05", "0.95]"]
    np.testing.assert_allclose(params["Coef."], ols_res.params, rtol=1e-12)
    np.testing.assert_allclose(params["Std.Err."], ols_res.bse, rtol=1e-12)


def test_summary_add_base_glm_uses_z(glm_res):
    from statsmodels.iolib.summary2 import Summary

    smry = Summary()
    smry.add_base(glm_res)
    assert list(smry.tables[1].columns)[2:4] == ["z", "P>|z|"]
    assert smry.title == "Results: Generalized linear model"
    # the z statistics are the ones of the results
    np.testing.assert_allclose(smry.tables[1]["z"], glm_res.tvalues,
                               rtol=1e-12)


def test_summary_col_without_r2_attributes(logit_res):
    from statsmodels.iolib.summary2 import summary_col

    # Logit results have no R-squared: no R-squared rows are added
    tab = summary_col(logit_res).tables[0]
    assert "R-squared" not in "".join(tab.index)
    assert list(tab.index) == ["const", "", "x1", "", "x2", ""]
    coefs = tab["z"].to_numpy()
    for i, value in enumerate(logit_res.params):
        assert coefs[2 * i] == f"{value:.4f}"
        assert coefs[2 * i + 1] == f"({logit_res.bse.iloc[i]:.4f})"


def test_summary_col_r2_blank_for_other_models(ols_res, logit_res):
    from statsmodels.iolib.summary2 import summary_col

    tab = summary_col([ols_res, logit_res]).tables[0]
    assert list(tab.columns) == ["y", "z"]
    assert tab.loc["R-squared", "y"] == f"{ols_res.rsquared:.4f}"
    assert tab.loc["R-squared Adj.", "y"] == f"{ols_res.rsquared_adj:.4f}"
    assert tab.loc["R-squared", "z"] == ""
    assert tab.loc["R-squared Adj.", "z"] == ""


def _multinomial_data(n=300):
    rng = np.random.default_rng(12345)
    x = pd.DataFrame(rng.standard_normal((n, 2)), columns=["x1", "x2"])
    # the category labels are not 0, 1, 2
    z = 0.4 * x["x1"] + rng.logistic(size=n)
    y = pd.Series(np.digitize(z, [-0.7, 0.7]) + 5, name="y")
    return y, x


@pytest.fixture(scope="module")
def mnlogit_res():
    from statsmodels.discrete.discrete_model import MNLogit

    y, x = _multinomial_data()
    return MNLogit(y, add_constant(x)).fit(disp=0)


def _expected_column(res, i):
    # coefficients and standard errors of equation i, computed independently
    params, bse = np.asarray(res.params), np.asarray(res.bse)
    pvalues = np.asarray(res.pvalues)
    out = []
    for coef, se, pvalue in zip(params[:, i], bse[:, i], pvalues[:, i], strict=True):
        n_stars = sum(pvalue < level for level in (0.1, 0.05, 0.01))
        out += [f"{coef:.4f}" + "*" * n_stars, f"({se:.4f})"]
    return out


def test_summary_col_mnlogit(mnlogit_res):
    tab = summary_col(mnlogit_res, stars=True).tables[0]
    assert list(tab.index) == ["const", "", "x1", "", "x2", ""]
    # one column for each category but the reference category 5
    assert list(tab.columns) == ["y=6", "y=7"]
    for i in range(2):
        assert list(tab.iloc[:, i]) == _expected_column(mnlogit_res, i)
    # the stars are those of the p-values of the equation
    assert "*" not in tab["y=6"].iloc[2]
    assert tab["y=7"].iloc[2].endswith("***")


def test_summary_col_mnlogit_arrays(mnlogit_res):
    from statsmodels.discrete.discrete_model import MNLogit

    y, x = _multinomial_data()
    res = MNLogit(y.to_numpy(), add_constant(x.to_numpy())).fit(disp=0)
    tab = summary_col(res).tables[0]
    expected = summary_col(mnlogit_res).tables[0]
    assert list(tab.columns) == list(expected.columns)
    assert_equal(tab.to_numpy(), expected.to_numpy())


def test_summary_col_mnlogit_other_models(mnlogit_res):
    y, x = _multinomial_data()
    ols = OLS(y, add_constant(x[["x1"]])).fit()
    info = {"N": lambda res: f"{int(res.nobs)}", "Model": lambda res: res.model_name}
    ols.model_name, mnlogit_res.model_name = "ols", "mnl"
    try:
        tab = summary_col([ols, mnlogit_res, ols], info_dict=info).tables[0]
    finally:
        del mnlogit_res.model_name
    assert list(tab.columns) == ["y I", "y=6 I", "y=7 I", "y II"]
    # the R-squared rows are blank and the model info is repeated
    assert list(tab.loc["R-squared"].iloc[1:3]) == ["", ""]
    assert list(tab.loc["N"]) == ["300"] * 4
    assert list(tab.loc["Model"]) == ["ols", "mnl", "mnl", "ols"]
    alone = summary_col(mnlogit_res).tables[0]
    assert_equal(tab.iloc[:6, 1:3].to_numpy(), alone.to_numpy())
    assert list(tab["y I"]) == list(tab["y II"])
    assert tab["y I"].iloc[4] == ""


def test_summary_col_mnlogit_names(mnlogit_res, ols_res):
    results = [mnlogit_res, ols_res, mnlogit_res]
    tab = summary_col(results, model_names=["A", "B", "C"]).tables[0]
    assert list(tab.columns) == ["A y=6", "A y=7", "B", "C y=6", "C y=7"]
    tab = summary_col([mnlogit_res] * 2, model_names=["A", "A"]).tables[0]
    assert list(tab.columns) == ["A y=6 I", "A y=7 I", "A y=6 II", "A y=7 II"]


def test_summary_col_mnlogit_order(mnlogit_res):
    tab = summary_col(
        mnlogit_res, regressor_order=["x2", "const"], drop_omitted=True
    ).tables[0]
    assert list(tab.index) == ["x2", "", "const", ""]
    full = summary_col(mnlogit_res).tables[0]
    assert_equal(tab.to_numpy(), full.to_numpy()[[4, 5, 0, 1]])


def test_summary_col_mnlogit_fixed_effects():
    from statsmodels.discrete.discrete_model import MNLogit

    y, x = _multinomial_data()
    data = x.assign(y=y, g=np.arange(len(y)) % 3)
    mnl = MNLogit.from_formula("y ~ x1 + C(g)", data).fit(disp=0)
    ols = OLS.from_formula("y ~ x1", data).fit()
    tab = summary_col([ols, mnl], fixed_effects=["g"]).tables[0]
    assert list(tab.loc["g FE"]) == ["", "Yes", "Yes"]
    assert not any("C(g)" in name for name in tab.index)


def test_summary_col_conditional_mnlogit():
    from statsmodels.discrete.conditional_models import ConditionalMNLogit

    y, x = _multinomial_data(120)
    groups = np.arange(len(y)) // 6
    res = ConditionalMNLogit(y - 5, x, groups=groups).fit(rng=0)
    tab = summary_col(res, stars=True).tables[0]
    assert list(tab.columns) == ["y=1", "y=2"]
    assert list(tab.index) == ["x1", "", "x2", ""]
    for i in range(2):
        assert list(tab.iloc[:, i]) == _expected_column(res, i)


def test_summary_col_info_dict_per_model(ols_res, logit_res):
    from statsmodels.iolib.summary2 import summary_col

    # A nested dict is used only for the model named by its key
    info_dict = {
        "N": lambda x: f"{int(x.nobs):d}",
        "OLS": {"R2": lambda x: f"{x.rsquared:.3f}"},
    }
    tab = summary_col([ols_res, logit_res], info_dict=info_dict).tables[0]
    assert tab.loc["R2", "y"] == f"{ols_res.rsquared:.3f}"
    assert tab.loc["R2", "z"] == ""
    assert tab.loc["N", "y"] == ""
    assert tab.loc["N", "z"] == "60"
    assert "OLS" not in tab.index


def test_summary_col_info_missing_attribute(ols_res, logit_res):
    from statsmodels.iolib.summary2 import summary_col

    # An info function that raises AttributeError for a model gives a blank
    info_dict = {"R2": lambda x: f"{x.rsquared:.3f}"}
    tab = summary_col([ols_res, logit_res], info_dict=info_dict).tables[0]
    assert tab.loc["R2", "y"] == f"{ols_res.rsquared:.3f}"
    assert tab.loc["R2", "z"] == ""


@pytest.mark.parametrize("convert", [list, tuple, np.array, pd.Series],
                         ids=["list", "tuple", "ndarray", "Series"])
def test_summary_col_results_sequences(ols_res, logit_res, convert):
    from statsmodels.iolib.summary2 import summary_col

    # np.array would try to build a 2-D array out of the results
    results = pd.Series([ols_res, logit_res], dtype=object)
    if convert is np.array:
        results = results.to_numpy()
    elif convert is not pd.Series:
        results = convert(results)
    expected = summary_col([ols_res, logit_res]).tables[0]
    pd.testing.assert_frame_equal(summary_col(results).tables[0], expected)


def test_summary_col_results_empty():
    from statsmodels.iolib.summary2 import summary_col

    with pytest.raises(ValueError, match="at least one"):
        summary_col([])
    with pytest.raises(ValueError, match="at least one"):
        summary_col(())


@pytest.mark.parametrize("convert", [list, tuple, np.array, pd.Index],
                         ids=["list", "tuple", "ndarray", "Index"])
def test_summary_col_model_names_sequences(ols_res, logit_res, convert):
    from statsmodels.iolib.summary2 import summary_col

    names = ["first", "second"]
    tab = summary_col([ols_res, logit_res], model_names=convert(names))
    assert list(tab.tables[0].columns) == names


def test_summary_col_model_names_str(ols_res):
    from statsmodels.iolib.summary2 import summary_col

    tab = summary_col(ols_res, model_names="only").tables[0]
    assert list(tab.columns) == ["only"]


def test_summary_col_model_names_length(ols_res, logit_res):
    from statsmodels.iolib.summary2 import summary_col

    with pytest.raises(ValueError, match="1 names for 2 results"):
        summary_col([ols_res, logit_res], model_names=["one"])
    # extra names were ignored: they still are, with a warning
    with pytest.warns(FutureWarning, match="more names than"):
        tab = summary_col([ols_res], model_names=["one", "two"]).tables[0]
    assert list(tab.columns) == ["one"]


@pytest.mark.parametrize("order", [["x1"], ("x1",), np.array(["x1"]), "x1"],
                         ids=["list", "tuple", "ndarray", "str"])
def test_summary_col_regressor_order_sequences(ols_res, order):
    from statsmodels.iolib.summary2 import summary_col

    tab = summary_col(ols_res, regressor_order=order).tables[0]
    assert list(tab.index)[:6] == ["x1", "", "const", "", "x2", ""]


@pytest.mark.parametrize("fixed", ["occupation", ("occupation",),
                                   np.array(["occupation"])],
                         ids=["str", "tuple", "ndarray"])
def test_summary_col_fixed_effects_sequences(fixed):
    from statsmodels.datasets.fair import load_pandas
    from statsmodels.iolib.summary2 import summary_col

    df_fair = load_pandas().data
    res = OLS.from_formula("affairs ~ yrs_married + C(occupation)",
                           df_fair).fit()
    expected = summary_col(res, fixed_effects=["occupation"]).tables[0]
    tab = summary_col(res, fixed_effects=fixed).tables[0]
    # a str is one variable, not the characters "o", "c", "c", ...
    assert "occupation FE" in tab.index
    assert not any(label.endswith(" FE") and len(label) == 4
                   for label in tab.index)
    pd.testing.assert_frame_equal(tab, expected)


def test_summary_col_fixed_effects_elements(ols_res):
    from statsmodels.iolib.summary2 import summary_col

    with pytest.raises(TypeError, match="fixed_effects must be a string"):
        summary_col(ols_res, fixed_effects=["x1", 1])


@pytest.mark.parametrize("name", ["stars", "drop_omitted", "include_r2"])
def test_summary_col_flags(ols_res, name):
    from statsmodels.iolib.summary2 import summary_col

    # NumPy bools and 0/1 are accepted ...
    expected = summary_col(ols_res, **{name: True}).tables[0]
    for flag in (np.True_, 1):
        tab = summary_col(ols_res, **{name: flag}).tables[0]
        pd.testing.assert_frame_equal(tab, expected)
    # ... anything else warns as in the other functions
    with pytest.warns(FutureWarning, match=name):
        summary_col(ols_res, **{name: "yes"})


def test_summary_col_stars_values(ols_res):
    from statsmodels.iolib.summary2 import summary_col

    tab = summary_col(ols_res, stars=np.True_).tables[0]
    # the p-value of the constant and of x1 are below 0.01
    assert tab.loc["x1", "y"] == f"{ols_res.params['x1']:.4f}***"


@pytest.mark.parametrize("float_format", [1, None, 0.5, b"%.2f"])
def test_summary_col_float_format_type(ols_res, float_format):
    from statsmodels.iolib.summary2 import summary_col

    with pytest.raises(TypeError, match="float_format must be a string"):
        summary_col(ols_res, float_format=float_format)


@pytest.mark.parametrize("info_dict", [[("N", len)], "N", 5])
def test_summary_col_info_dict_type(ols_res, info_dict):
    from statsmodels.iolib.summary2 import summary_col

    with pytest.raises(TypeError, match="info_dict"):
        summary_col(ols_res, info_dict=info_dict)


@pytest.mark.parametrize("name", ["model_names", "regressor_order",
                                  "fixed_effects"])
@pytest.mark.parametrize("empty", [0, False, "", {}],
                         ids=["0", "False", "str", "dict"])
def test_summary_col_falsy_names_deprecated(ols_res, name, empty):
    from statsmodels.iolib.summary2 import summary_col

    # these were treated as "no names" before 0.16.0 and still are
    expected = summary_col(ols_res).tables[0]
    with pytest.warns(FutureWarning, match=f"{name}=.* is not a sequence"):
        tab = summary_col(ols_res, **{name: empty}).tables[0]
    pd.testing.assert_frame_equal(tab, expected)


@pytest.mark.parametrize("name", ["model_names", "regressor_order",
                                  "fixed_effects"])
@pytest.mark.parametrize("empty", [[], (), np.array([]), pd.Index([])],
                         ids=["list", "tuple", "ndarray", "Index"])
def test_summary_col_empty_names(ols_res, name, empty):
    from statsmodels.iolib.summary2 import summary_col

    # an empty sequence is "no names", without a warning
    expected = summary_col(ols_res).tables[0]
    tab = summary_col(ols_res, **{name: empty}).tables[0]
    pd.testing.assert_frame_equal(tab, expected)


@pytest.mark.parametrize("empty", [0, False, "", [], ()],
                         ids=["0", "False", "str", "list", "tuple"])
def test_summary_col_falsy_info_dict_deprecated(ols_res, empty):
    from statsmodels.iolib.summary2 import summary_col

    expected = summary_col(ols_res).tables[0]
    with pytest.warns(FutureWarning, match="info_dict=.* is not a dict"):
        tab = summary_col(ols_res, info_dict=empty).tables[0]
    pd.testing.assert_frame_equal(tab, expected)
    # an empty dict is a dict
    tab = summary_col(ols_res, info_dict={}).tables[0]
    pd.testing.assert_frame_equal(tab, expected)
class TestSummaryLabels:
    """
    Test that the labels are correctly set in the summary table"""

    @classmethod
    def setup_class(cls):
        y = [1, 1, 4, 2] * 4
        x = add_constant([1, 2, 3, 4] * 4)
        cls.mod = OLS(endog=y, exog=x).fit()

    def test_summary_col_r2(
        self,
    ):
        # GH 6578
        table = summary_col(results=self.mod, include_r2=True)
        assert "R-squared  " in str(table)
        assert "R-squared Adj." in str(table)

    def test_absence_of_r2(
        self,
    ):
        table = summary_col(results=self.mod, include_r2=False)
        assert "R-squared" not in str(table)
        assert "R-squared Adj." not in str(table)


def _body(smry):
    # the rows of the table, split into cells
    return [line.split() for line in smry.as_text().split("\n")
            if line and not set(line) <= set("=-")]


@pytest.mark.parametrize(
    "table",
    [
        np.array([[1.0, 2.5], [3.0, 4.0]]),
        [[1.0, 2.5], [3.0, 4.0]],
        ((1.0, 2.5), (3.0, 4.0)),
        pd.DataFrame([[1.0, 2.5], [3.0, 4.0]]),
    ],
    ids=["ndarray", "list", "tuple", "DataFrame"],
)
def test_summary_add_df_array_like(table):
    from statsmodels.iolib.summary2 import Summary

    smry = Summary()
    smry.add_df(table, index=False, header=False)
    assert isinstance(smry.tables[0], pd.DataFrame)
    assert _body(smry) == [["1.0000", "2.5000"], ["3.0000", "4.0000"]]


@pytest.mark.parametrize(
    "column",
    [np.array([1.5, 2.5]), [1.5, 2.5], pd.Series([1.5, 2.5], name="s")],
    ids=["ndarray", "list", "Series"],
)
def test_summary_add_df_one_dimensional(column):
    from statsmodels.iolib.summary2 import Summary

    smry = Summary()
    smry.add_df(column, index=False, header=False)
    assert smry.tables[0].shape == (2, 1)
    assert _body(smry) == [["1.5000"], ["2.5000"]]


def test_summary_add_df_array_with_index_and_header():
    from statsmodels.iolib.summary2 import Summary

    smry = Summary()
    smry.add_df(np.array([[1.0, 2.5]]))
    # the default labels of a DataFrame
    assert _body(smry) == [["0", "1"], ["0", "1.0000", "2.5000"]]


def test_summary_add_df_not_two_dimensional():
    from statsmodels.iolib.summary2 import Summary

    with pytest.raises(ValueError, match="2-d"):
        Summary().add_df(np.ones((2, 2, 2)))


def test_summary_add_array_one_dimensional():
    from statsmodels.iolib.summary2 import Summary

    smry = Summary()
    smry.add_array([1.5, 2.5])
    assert smry.tables[0].shape == (2, 1)
    assert _body(smry) == [["1.5000"], ["2.5000"]]

def test_summarycol_fixed_effects_before_info_dict():
    # gh-9282: the fixed-effects indicator rows belong with the
    # parameters, i.e. before the rows generated from info_dict
    from statsmodels.datasets.fair import load_pandas

    df_fair = load_pandas().data

    res0 = OLS.from_formula("affairs ~ yrs_married", df_fair).fit()
    form1 = "affairs ~ yrs_married + C(occupation)"
    res1 = OLS.from_formula(form1, df_fair).fit()

    summary = summary_col(
        [res0, res1],
        model_names=["ols0", "ols1"],
        float_format="%0.2f",
        info_dict={"N": lambda x: f"{int(x.nobs):d}"},
        fixed_effects=["occupation"],
    )

    assert list(summary.tables[0].index) == [
        "Intercept",
        "",
        "yrs_married",
        "",
        "occupation FE",
        "R-squared",
        "R-squared Adj.",
        "N",
    ]


@pytest.mark.parametrize(
    "model, paren, expected_label, stat_attr",
    [
        ("ols_res", "se", "Standard errors in parentheses.", "bse"),
        ("ols_res", "SE", "Standard errors in parentheses.", "bse"),
        ("ols_res", "t", "t-statistics in parentheses.", "tvalues"),
        ("ols_res", "stat", "t-statistics in parentheses.", "tvalues"),
        ("ols_res", "p", "p-values in parentheses.", "pvalues"),
        ("ols_res", None, None, None),
        ("logit_res", "se", "Standard errors in parentheses.", "bse"),
        ("logit_res", "z", "z-statistics in parentheses.", "tvalues"),
        ("logit_res", "stat", "z-statistics in parentheses.", "tvalues"),
        ("logit_res", "p", "p-values in parentheses.", "pvalues"),
        ("logit_res", None, None, None),
    ],
)
def test_summarycol_parentheses_options(
    request, model, paren, expected_label, stat_attr
):
    # gh-8996
    reg = request.getfixturevalue(model)
    smry = summary_col([reg], parentheses=paren, float_format="%.4f")
    if expected_label is None:
        assert smry.extra_txt == []
        assert "(" not in str(smry)
        expected_idx = (
            ["const", "x1", "x2", "R-squared", "R-squared Adj."]
            if hasattr(reg, "rsquared")
            else ["const", "x1", "x2"]
        )
        assert list(smry.tables[0].index) == expected_idx
    else:
        assert smry.extra_txt == [expected_label]
        stat_val = getattr(reg, stat_attr).iloc[0]
        assert f"({stat_val:.4f})" in str(smry)


def test_summarycol_parentheses_mixed_and_errors(ols_res, logit_res):
    # gh-8996
    mixed = summary_col([ols_res, logit_res], parentheses="stat", float_format="%.4f")
    assert mixed.extra_txt == ["Test statistics in parentheses."]
    assert f"({ols_res.tvalues.iloc[0]:.4f})" in str(mixed)
    assert f"({logit_res.tvalues.iloc[0]:.4f})" in str(mixed)

    with pytest.raises(ValueError, match="use_t is False"):
        summary_col([logit_res], parentheses="t")
    with pytest.raises(ValueError, match="use_t is False"):
        summary_col([ols_res, logit_res], parentheses="t")
    with pytest.raises(ValueError, match="use_t is True"):
        summary_col([ols_res], parentheses="z")
    with pytest.raises(ValueError, match="use_t is True"):
        summary_col([ols_res, logit_res], parentheses="z")
    with pytest.raises(ValueError, match="parentheses must be one of"):
        summary_col([ols_res], parentheses="unsupported")
    with pytest.raises(TypeError, match="parentheses must be a string"):
        summary_col([ols_res], parentheses=False)


@pytest.mark.parametrize("parentheses", ["se", None], ids=["se", "none"])
@pytest.mark.parametrize("drop_omitted", [False, True], ids=["keep", "drop"])
def test_summarycol_parentheses_regressor_order(ols_res, parentheses, drop_omitted):
    # gh-8996
    x_short = add_constant(ols_res.model.exog[:, 1])
    reg_short = OLS(ols_res.model.endog, x_short).fit()

    smry = summary_col(
        [reg_short, ols_res],
        regressor_order=["x1", "const"],
        drop_omitted=drop_omitted,
        parentheses=parentheses,
    )
    idx = list(smry.tables[0].index)
    if parentheses is None:
        expected = ["x1", "const"]
        if not drop_omitted:
            expected.append("x2")
        expected += ["R-squared", "R-squared Adj."]
    else:
        expected = ["x1", "", "const", ""]
        if not drop_omitted:
            expected += ["x2", ""]
        expected += ["R-squared", "R-squared Adj."]
    assert idx == expected


@pytest.mark.parametrize("parentheses", ["se", None], ids=["se", "none"])
def test_summarycol_parentheses_fixed_effects(parentheses):
    # gh-8996
    from statsmodels.datasets.fair import load_pandas

    df_fair = load_pandas().data
    res = OLS.from_formula(
        "affairs ~ yrs_married + educ + C(occupation)", df_fair
    ).fit()

    smry = summary_col(
        [res],
        fixed_effects=["occupation"],
        float_format="%.2f",
        parentheses=parentheses,
    )
    idx = list(smry.tables[0].index)
    if parentheses is None:
        assert idx == [
            "Intercept",
            "yrs_married",
            "educ",
            "occupation FE",
            "R-squared",
            "R-squared Adj.",
        ]
    else:
        assert idx == [
            "Intercept",
            "",
            "yrs_married",
            "",
            "educ",
            "",
            "occupation FE",
            "R-squared",
            "R-squared Adj.",
        ]
    assert smry.tables[0].loc["occupation FE"].iloc[0] == "Yes"
    coef = res.params["yrs_married"]
    assert smry.tables[0].loc["yrs_married"].iloc[0] == f"{coef:.2f}"


def test_summarycol_float_format_dict(ols_res):
    # gh-8996
    from types import MappingProxyType

    fmt = {"coeff": "%.2f", "parentheses": "%.3f", "r2": "%.1f", "N": "%04d"}
    s = summary_col([ols_res], float_format=fmt, include_n=True)
    assert f"{ols_res.params.iloc[0]:.2f}" in str(s)
    assert f"({ols_res.bse.iloc[0]:.3f})" in str(s)
    assert f"{ols_res.rsquared:.1f}" in str(s)
    assert s.tables[0].loc["N"].iloc[0] == "0060"

    # Partial dict leaves unspecified keys at their defaults
    s_partial = summary_col(
        [ols_res], parentheses="t", float_format={"parentheses": "%.1f"}
    )
    assert f"{ols_res.params.iloc[0]:.4f}" in str(s_partial)
    assert f"({ols_res.tvalues.iloc[0]:.1f})" in str(s_partial)
    assert f"{ols_res.rsquared:.4f}" in str(s_partial)

    with pytest.raises(TypeError, match="float_format must be a string"):
        summary_col([ols_res], float_format=1234)
    with pytest.raises(TypeError, match="float_format must be a dict"):
        summary_col([ols_res], float_format=MappingProxyType({"coeff": "%.2f"}))
    with pytest.raises(TypeError, match="float_format\\['coeff'\\] must be a string"):
        summary_col([ols_res], float_format={"coeff": 123})


@pytest.mark.parametrize(
    "bad_fmt",
    [
        {"p": "%.1f"},
        {"unknown": "%.2f"},
        {"coefficient": "%.2f"},
        {"N": "invalid"},
        {"N": "%q"},
        {"coeff": "not_a_format"},
        {"r2": "%.2f %.2f"},
        "not_a_format",
        "%q",
        "",
    ],
)
def test_summarycol_float_format_invalid_values(ols_res, bad_fmt):
    with pytest.raises(ValueError, match="float_format"):
        summary_col([ols_res], float_format=bad_fmt, include_n=True)


@pytest.mark.parametrize(
    "include_r2, include_adj_r2, has_r2, has_adj",
    [
        (True, None, True, True),
        (False, None, False, False),
        (True, False, True, False),
        (False, True, False, True),
        (False, False, False, False),
    ],
)
def test_summarycol_granular_r2(
    ols_res, include_r2, include_adj_r2, has_r2, has_adj
):
    # gh-8996
    smry = summary_col(
        [ols_res], include_r2=include_r2, include_adj_r2=include_adj_r2
    )
    idx = list(smry.tables[0].index)
    assert ("R-squared" in idx) is has_r2
    assert ("R-squared Adj." in idx) is has_adj


def test_summarycol_include_n_and_info_dict(ols_res, logit_res, mnlogit_res):
    # gh-8996
    # Class-keyed info_dict with OLS + Logit still includes N for both
    class_info = {
        "OLS": {"AIC": lambda m: f"{m.aic:.1f}"},
        "Logit": {"LLF": lambda m: f"{m.llf:.1f}"},
    }
    s_mixed = summary_col([ols_res, logit_res], include_n=True, info_dict=class_info)
    tab = s_mixed.tables[0]
    assert list(tab.loc["N"]) == ["60", "60"]
    assert tab.loc["AIC", "y"] == f"{ols_res.aic:.1f}"
    assert tab.loc["AIC", "z"] == ""
    assert tab.loc["LLF", "y"] == ""
    assert tab.loc["LLF", "z"] == f"{logit_res.llf:.1f}"

    # Partial class-keyed N falls back to include_n where missing
    partial_n_info = {
        "OLS": {"N": lambda m: f"obs={int(m.nobs)}"},
        "Logit": {"LLF": lambda m: f"{m.llf:.1f}"},
    }
    tab_partial = summary_col(
        [ols_res, logit_res], include_n=True, info_dict=partial_n_info
    ).tables[0]
    assert list(tab_partial.loc["N"]) == ["obs=60", "60"]

    # include_n with MNLogit repeats N across all equation columns
    tab_mnl = summary_col([ols_res, mnlogit_res], include_n=True).tables[0]
    assert list(tab_mnl.loc["N"]) == ["60", "300", "300"]

    # include_n with fixed_effects and info_dict=None
    from statsmodels.datasets.fair import load_pandas

    df_fair = load_pandas().data
    res_fe = OLS.from_formula("affairs ~ yrs_married + C(occupation)", df_fair).fit()
    tab_fe = summary_col(
        [res_fe], fixed_effects=["occupation"], include_n=True
    ).tables[0]
    assert tab_fe.loc["N"].iloc[0] == str(int(res_fe.nobs))


@pytest.mark.parametrize(
    "nobs_val, expected",
    [
        ("N/A", "N/A"),
        (float("nan"), "nan"),
        (None, ""),
    ],
)
def test_summarycol_include_n_non_integer_nobs(ols_res, nobs_val, expected):
    class _DummyRes:
        def __init__(self, base, nobs):
            self.params = base.params
            self.bse = base.bse
            self.tvalues = base.tvalues
            self.pvalues = base.pvalues
            self.use_t = base.use_t
            self.model = base.model
            self._conf_int = base.conf_int()
            self.nobs = nobs

        def conf_int(self, alpha=0.05):
            return self._conf_int

    dummy = _DummyRes(ols_res, nobs_val)
    tab = summary_col([dummy], include_n=True).tables[0]
    assert tab.loc["N"].iloc[0] == expected


@pytest.mark.parametrize("param", ["include_n", "include_adj_r2"])
@pytest.mark.parametrize("bad_val", ["yes", 2])
def test_summarycol_new_bool_flags_validation(ols_res, param, bad_val):
    with pytest.raises(TypeError, match=f"{param} must be a bool"):
        summary_col([ols_res], **{param: bad_val})


def _info_table(res):
    # the model information table of summary2 as a dict of label to text
    table = res.summary2().tables[0].values
    left = dict(zip(table[:, 0], table[:, 1], strict=True))
    right = dict(zip(table[:, 2], table[:, 3], strict=True))
    return left | right


def _penalized_results(model):
    # results with effective degrees of freedom, which are not integers
    from statsmodels.gam.api import BSplines, GLMGam
    from statsmodels.regression.penalized import TheilGLS

    rng = np.random.default_rng(20261221)
    nobs = 60
    if model == "GLMGam":
        x = np.sort(rng.uniform(0, 1, nobs))
        y = np.sin(4 * x) + rng.normal(0, 0.3, nobs)
        smoother = BSplines(x, df=[8], degree=[3], constraints="center")
        return GLMGam(y, np.ones((nobs, 1)), smoother=smoother, alpha=[0.5]).fit()
    exog = add_constant(rng.standard_normal((nobs, 3)))
    y = exog @ [1.0, 0.5, 0.5, 0.2] + rng.standard_normal(nobs)
    return TheilGLS(y, exog, r_matrix=[[0, 1, -1, 0]]).fit(pen_weight=1.0)


@pytest.mark.parametrize("model", ["GLMGam", "TheilGLS"])
def test_summary2_fractional_df(model):
    # summary2 shows degrees of freedom that are not integers with two
    # decimals, as summary does. Before, they were truncated to integers.
    from statsmodels.iolib.summary import d_or_f

    res = _penalized_results(model)
    info = _info_table(res)
    for label, df in [("Df Model:", res.df_model), ("Df Residuals:", res.df_resid)]:
        # not an integer, also when rounded to two decimals
        assert 0.01 < df % 1 < 0.99
        assert info[label] == f"{df:.2f}"
        assert info[label] == d_or_f(df).strip()


def test_summary2_fractional_df_as_summary():
    # the same text as in GLMGam.summary (TheilGLS.summary has its own
    # format with four significant digits)
    res = _penalized_results("GLMGam")
    info = _info_table(res)
    text = res.summary().as_text()
    for label in ["Df Model:", "Df Residuals:"]:
        match = re.search(rf"{re.escape(label)}\s+(\S+)", text)
        assert match.group(1) == info[label]


def test_summary2_integer_df():
    # integer degrees of freedom are shown as integers, as before
    from statsmodels.iolib.summary2 import summary_model

    rng = np.random.default_rng(20261221)
    exog = add_constant(rng.standard_normal((40, 2)))
    y = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(40)
    res = OLS(y, exog).fit()
    info = summary_model(res)
    assert info["Df Model:"] == "     2"
    assert info["Df Residuals:"] == "    37"
    info = _info_table(res)
    assert info["Df Model:"] == "2"
    assert info["Df Residuals:"] == "37"


@pytest.mark.parametrize("view", ["keys", "values"])
def test_summary_params_xname_view_deprecated(ols_res, view):
    from statsmodels.iolib.summary2 import summary_params

    names = ["a", "b", "c"]
    if view == "keys":
        given = dict.fromkeys(names).keys()
    else:
        given = dict(enumerate(names)).values()
    with pytest.warns(FutureWarning, match="as xname are deprecated"):
        tab = summary_params(ols_res, xname=given)
    pd.testing.assert_frame_equal(tab, summary_params(ols_res, xname=names))


def test_summary_params_xname_tuples_deprecated(ols_res):
    from statsmodels.iolib.summary2 import summary_params

    names = [("y", "a"), ("y", "b"), ("z", "c")]
    with pytest.warns(FutureWarning, match="Tuples as xname are deprecated"):
        tab = summary_params(ols_res, xname=names)
    assert tab.index.nlevels == 2
    assert list(tab.index) == names
    np.testing.assert_allclose(tab["Coef."], ols_res.params, rtol=1e-12)


def test_summary_col_model_names_tuples_deprecated(ols_res):
    names = [("a", "1"), ("a", "2")]
    expected = summary_col([ols_res] * 2, model_names=["u", "v"]).tables[0]
    with pytest.warns(FutureWarning, match="Tuples as model_names"):
        tab = summary_col([ols_res] * 2, model_names=names).tables[0]
    assert list(tab.columns) == names
    np.testing.assert_array_equal(tab.to_numpy(), expected.to_numpy())
    # repeated tuples raised in 0.15.0
    with pytest.raises(ValueError, match="model_names"):
        summary_col([ols_res] * 2, model_names=[("a", "1")] * 2)

