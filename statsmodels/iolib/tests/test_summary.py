"""examples to check summary, not converted to tests yet"""

import re
import time
from types import SimpleNamespace
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest

from statsmodels.datasets import macrodata
from statsmodels.discrete.discrete_model import MNLogit
from statsmodels.iolib import summary as summary_module
from statsmodels.iolib.summary import (
    Summary,
    d_or_f,
    forg,
    summary,
    summary_params,
    summary_params_2d,
    summary_params_2dflat,
    summary_params_frame,
    summary_return,
    summary_top,
    table_extend,
)
from statsmodels.regression.linear_model import OLS
from statsmodels.robust.robust_linear_model import RLM
from statsmodels.tools.tools import add_constant


def test_escaped_variable_name():
    # Rename 'cpi' column to 'CPI_'
    data = macrodata.load().data
    data = data.rename(columns={"cpi": "CPI_"})

    mod = OLS.from_formula("CPI_ ~ 1 + np.log(realgdp)", data=data)
    res = mod.fit()
    assert "CPI\\_" in res.summary().as_latex()
    assert "CPI_" in res.summary().as_text()


def test_wrong_len_xname():
    rs = np.random.RandomState(8390293)
    y = rs.randn(100)
    x = rs.randn(100, 2)
    res = OLS(y, x).fit()
    with pytest.raises(ValueError):
        res.summary(xname=["x1"])
    with pytest.raises(ValueError):
        res.summary(xname=["x1", "x2", "x3"])


@pytest.fixture(scope="module")
def ols_res():
    rng = np.random.default_rng(20261130)
    x = add_constant(rng.standard_normal((50, 2)))
    y = x @ [1.0, 0.5, -0.3] + rng.standard_normal(50)
    return OLS(y, x).fit()


@pytest.fixture(scope="module")
def mnl_res():
    # Three outcomes, drawn by inverting the cdf of the multinomial logit
    # probabilities, so that params has the shape (k_exog, 2).
    rng = np.random.default_rng(20261130)
    x = add_constant(rng.standard_normal((300, 2)))
    eta = np.column_stack([np.zeros(300), x @ [0.3, 0.5, -0.5], x @ [-0.2, 0.1, 0.8]])
    prob = np.exp(eta)
    prob /= prob.sum(1)[:, None]
    y = (rng.uniform(size=300)[:, None] > prob.cumsum(1)).sum(1)
    return MNLogit(y, x).fit(disp=0)


@pytest.fixture
def fixed_time(monkeypatch):
    # Thursday, 2 January 2020, 03:04:05
    now = time.struct_time((2020, 1, 2, 3, 4, 5, 3, 2, -1))
    fake_time = SimpleNamespace(localtime=lambda: now, strftime=time.strftime)
    monkeypatch.setattr(summary_module, "time", fake_time)


def _row(table, label):
    """Whitespace separated tokens of the first line that starts with label"""
    for line in str(table).splitlines():
        tokens = line.split()
        if tokens[:1] == [label]:
            return tokens
    raise AssertionError(f"no row {label!r} in\n{table}")


def _stub_results(params, bse, tvalues, pvalues, conf_int, **kwargs):
    # Results-like object without a model that has names, as used by
    # callers of summary_params that pass the statistics as a tuple.
    stub = SimpleNamespace(model=SimpleNamespace(), params=params, **kwargs)
    return stub, (stub, params, bse, tvalues, pvalues, conf_int)


@pytest.mark.parametrize(
    "x, prec, expected",
    [
        (1.23456, 3, "    1.235"),
        (-0.5, 3, "   -0.500"),
        (9999.5, 3, " 9999.500"),
        (1e4, 3, "    1e+04"),
        (123456.0, 3, " 1.23e+05"),
        (1e-4, 3, "    0.000"),
        (1.5e-5, 3, "  1.5e-05"),
        (2.5, 4, "    2.5000"),
        (-0.00012, 4, "   -0.0001"),
        (1e-4, 4, "    0.0001"),
        (9.9e-5, 4, "   9.9e-05"),
        (12345.678, 4, " 1.235e+04"),
        (1e4, 4, "     1e+04"),
        (0.0, 4, "         0"),
        (np.array([[2.5]]), 4, "    2.5000"),
        (np.float64(-1.5), 3, "   -1.500"),
    ],
)
def test_forg(x, prec, expected):
    assert forg(x, prec=prec) == expected


def test_forg_default_precision():
    assert forg(1.23456) == "    1.235"


@pytest.mark.parametrize("prec", [2, 5])
def test_forg_invalid_precision(prec):
    with pytest.raises(ValueError, match="must be either 3 or 4"):
        forg(1.0, prec=prec)


@pytest.mark.parametrize(
    "x, expected",
    [
        (5.0, "     5"),
        (7, "     7"),
        (np.int64(12), "    12"),
        (123456, "123456"),
        (5.5, "    5.50"),
        (1234.567, " 1234.57"),
    ],
)
def test_d_or_f(x, expected):
    assert d_or_f(x) == expected


@pytest.mark.parametrize("width, expected", [(6, "   NaN"), (8, "     NaN")])
def test_d_or_f_nan(width, expected):
    assert d_or_f(np.nan, width=width) == expected


def _legacy_results(res, model_name):
    # The old summary function calls res.t(), which no results class of
    # statsmodels has, so it is reached with a results-like object.
    model = type(model_name, (), {})()
    model.endog_names = "y"
    model.exog_names = list(res.model.exog_names)
    return SimpleNamespace(
        model=model,
        params=res.params,
        bse=res.bse,
        pvalues=res.pvalues,
        nobs=res.nobs,
        df_model=res.df_model,
        df_resid=res.df_resid,
        t=lambda: res.tvalues,
        conf_int=res.conf_int,
    )


def _legacy_summary(*args, **kwargs):
    with pytest.warns(FutureWarning, match="summary is deprecated"):
        return summary(*args, **kwargs)


def test_legacy_summary_deprecated(ols_res):
    res = _legacy_results(ols_res, "OLS")
    with pytest.warns(FutureWarning, match="removed after statsmodels 0.18") as rec:
        summary(res, returns="print")
    # the warning points at the caller
    assert rec[0].filename == __file__


@pytest.mark.parametrize(
    "model_name, title, stat, prob",
    [
        ("OLS", "Ordinary least squares", "t", "P>|t|"),
        ("GLS", "Generalized least squares", "t", "P>|t|"),
        ("GLSAR", "Generalized least squares with AR(p)", "t", "P>|t|"),
        ("WLS", "Weighted least squares", "t", "P>|t|"),
        ("GLM", "Generalized linear model", "t", "P>|t|"),
        ("RLM", "Robust linear model", "z", "P>|z|"),
    ],
)
def test_legacy_summary_print(ols_res, model_name, title, stat, prob):
    out = _legacy_summary(_legacy_results(ols_res, model_name), returns="print")
    assert title in out
    assert re.search(rf"Model type:\s+{model_name}\b", out)
    header = next(ln for ln in out.splitlines() if "Conf. Interval" in ln)
    assert header.split() == [
        "coef", "std", "err", stat, prob, "95.0%", "Conf.", "Interval"
    ]
    nobs = float(next(ln for ln in out.splitlines() if "Number of Obs:" in ln)
                 .split("Number of Obs:")[1].split()[0])
    assert nobs == ols_res.nobs
    conf_int = ols_res.conf_int()
    for i, name in enumerate(ols_res.model.exog_names):
        tokens = _row(out, name)
        coef, bse, tval, pval = (float(v) for v in tokens[1:5])
        low, upp = (float(v.strip("(),")) for v in tokens[5:7])
        # four significant digits for coef, four decimals for the others
        assert_allclose(coef, ols_res.params[i], rtol=1e-3)
        assert_allclose(bse, ols_res.bse[i], rtol=1e-3)
        assert_allclose(tval, ols_res.tvalues[i], rtol=1e-3)
        assert_allclose(pval, ols_res.pvalues[i], atol=6e-5)
        assert_allclose([low, upp], conf_int[i], rtol=1e-4)


def test_legacy_summary_title_and_names(ols_res):
    res = _legacy_results(ols_res, "OLS")
    out = _legacy_summary(res, xname=["a", "b", "c"], title="My title", alpha=0.1,
                         returns="print")
    assert "My title" in out
    assert "Ordinary least squares" not in out
    assert [_row(out, n)[0] for n in "abc"] == ["a", "b", "c"]
    header = next(ln for ln in out.splitlines() if "Conf. Interval" in ln)
    assert "90.0% Conf. Interval" in header
    # the confidence interval uses alpha
    tokens = _row(out, "a")
    assert_allclose(
        [float(v.strip("(),")) for v in tokens[5:7]],
        ols_res.conf_int(0.1)[0],
        rtol=1e-4,
    )


def test_legacy_summary_default_names(ols_res):
    res = _legacy_results(ols_res, "OLS")
    del res.model.exog_names
    del res.model.endog_names
    out = _legacy_summary(res, returns="print")
    assert [_row(out, f"var_{i}")[0] for i in range(3)] == [
        "var_0", "var_1", "var_2"
    ]
    assert "y" in next(ln for ln in out.splitlines() if "Dependent Variable:" in ln)


def test_legacy_summary_wrong_len_xname(ols_res):
    # the length of xname is checked before anything else is computed
    with pytest.raises(ValueError, match=r"number of model parameters \(3\)"):
        _legacy_summary(ols_res, xname=["x1", "x2"])


@pytest.fixture
def top_items():
    return [
        ("Model:", None),
        ("Dep. Variable:", None),
        ("No. Observations:", None),
        ("Df Model:", None),
        ("Df Residuals:", None),
        ("Log-Likelihood:", None),
    ]


def _check_top_items(text, res, yname):
    def value(label):
        match = re.search(rf"{re.escape(label)}\s+(\S+)", text)
        assert match, f"{label} not in\n{text}"
        return match.group(1)

    assert value("Model:") == "OLS"
    assert value("Dep. Variable:") == yname
    assert float(value("No. Observations:")) == res.nobs
    assert float(value("Df Model:")) == res.df_model
    assert float(value("Df Residuals:")) == res.df_resid
    assert_allclose(float(value("Log-Likelihood:")), res.llf, rtol=1e-5)


def test_summary_top_left_only(ols_res, top_items):
    table = summary_top(ols_res, title="Top", gleft=top_items, gright=[],
                        yname="outcome")
    text = str(table)
    assert "Top" in text.splitlines()[0]
    _check_top_items(text, ols_res, "outcome")
    # one table: title, rule, six rows, rule
    assert len(text.splitlines()) == 9


def test_summary_top_gright_none(ols_res, top_items):
    # no gright is the same as an empty gright, one table
    kwargs = {"title": "Top", "gleft": top_items, "yname": "outcome"}
    text = str(summary_top(ols_res, **kwargs))
    assert text == str(summary_top(ols_res, gright=[], **kwargs))
    assert len(text.splitlines()) == 9
    _check_top_items(text, ols_res, "outcome")


def test_summary_top_two_tables(ols_res, fixed_time):
    gleft = [("Model:", None), ("Dependent Variable:", None)]
    gright = [("Date:", None), ("Time:", None), ("Number of Obs:", None)]
    text = str(summary_top(ols_res, title="Two", gleft=gleft, gright=gright,
                           yname="outcome"))
    lines = text.splitlines()
    # the left table is padded to the three rows of the right table
    assert len(lines) == 3 + 3
    # the labels of the right table are indented by two spaces
    assert lines[2].rstrip() == (
        "Model:                             OLS   Date:                 "
        "Thu, 02 Jan 2020"
    )
    assert lines[3].rstrip() == (
        "Dependent Variable:            outcome   Time:                         "
        "03:04:05"
    )
    assert re.search(rf"Number of Obs:\s+{ols_res.nobs:.0f}(\.0)?$", lines[4].rstrip())
    assert lines[4].split()[0] == "Number"


def test_summary_top_pads_right_table(ols_res, top_items):
    gright = [("Time:", ["12:00:00"])]
    text = str(summary_top(ols_res, title="Pad", gleft=top_items, gright=gright))
    lines = text.splitlines()
    assert len(lines) == len(top_items) + 3
    assert lines[2].rstrip().endswith("12:00:00")
    assert not any("12:00:00" in ln for ln in lines[3:])
    _check_top_items(text, ols_res, "y")


def test_summary_top_default_title(ols_res):
    text = str(summary_top(ols_res, gleft=[("Model:", None)], gright=[]))
    assert text.splitlines()[0].strip() == "OLS Regression Results"


def test_summary_top_unknown_item(ols_res):
    with pytest.raises(KeyError):
        summary_top(ols_res, title="x", gleft=[("Not an item:", None)], gright=[])


def test_summary_top_default_items(ols_res, fixed_time):
    # gleft is None: the default table is used
    text = str(summary_top(ols_res, title="Defaults"))
    _check_top_items(text, ols_res, "y")
    assert re.search(r"Date:\s+Thu, 02 Jan 2020", text)
    # the default items are one table, without a right hand side
    assert len(text.splitlines()) == 7 + 3


def test_summary_top_default_items_no_llf(fixed_time):
    rng = np.random.default_rng(20261130)
    x = add_constant(rng.standard_normal((50, 2)))
    y = x @ [1.0, 0.5, -0.3] + rng.standard_normal(50)
    # the log-likelihood of a RLM is not implemented
    res = RLM(y, x).fit()
    text = str(summary_top(res, title="No llf"))
    assert "Log-Likelihood" not in text
    assert re.search(r"Df Residuals:\s+47", text)
    assert len(text.splitlines()) == 6 + 3


def test_summary_top_default_yname():
    res = SimpleNamespace(model=SimpleNamespace(), params=np.zeros(2))
    text = str(summary_top(res, title="T", gleft=[("Dep. Variable:", None)],
                           gright=[]))
    assert _row(text, "Dep.")[2:] == ["y"]


def test_summary_top_explicit_values(ols_res):
    gleft = [("Left", ["a"])]
    gright = [("Right 1", ["b"]), ("Right 2", ["c"])]
    text = str(summary_top(ols_res, title="Explicit", gleft=gleft, gright=gright))
    lines = text.splitlines()
    assert [ln.split() for ln in lines[2:4]] == [
        ["Left", "a", "Right", "1", "b"],
        ["Right", "2", "c"],
    ]


def test_summary_top_pairs_as_tuples_and_case(ols_res):
    # any sequence of pairs, and the case of the labels and title is kept
    gleft = (("MiXed Left", ["a"]), ["Other", ["b"]])
    gright = (("MiXed Right", ["c"]),)
    text = str(summary_top(ols_res, title="MiXed Title", gleft=gleft, gright=gright))
    assert text.splitlines()[0].strip() == "MiXed Title"
    assert [ln.split() for ln in text.splitlines()[2:4]] == [
        ["MiXed", "Left", "a", "MiXed", "Right", "c"],
        ["Other", "b"],
    ]


@pytest.mark.parametrize("title", [3, ["a"], b"a"])
def test_summary_top_title_not_str(ols_res, title):
    with pytest.raises(TypeError, match="title must be a string"):
        summary_top(ols_res, title=title, gleft=[("Left", ["a"])])


@pytest.mark.parametrize("side", ["gleft", "gright"])
@pytest.mark.parametrize("items", [3, [3], ["abc"], [("a", ["b"], 1)]])
def test_summary_top_items_not_pairs(ols_res, side, items):
    kwargs = {"gleft": [("Left", ["a"])], "gright": [("Right", ["b"])]}
    kwargs[side] = items
    exception = TypeError if items == 3 else ValueError
    with pytest.raises(exception, match=rf"{side} must be a sequence|element of {side}"):
        summary_top(ols_res, title="T", **kwargs)


def test_summary_top_gright_label_not_str(ols_res):
    with pytest.raises(TypeError, match="label of gright must be a string"):
        summary_top(
            ols_res, title="T", gleft=[("Left", ["a"])], gright=[(1, ["b"])]
        )


def test_summary_top_gleft_label_not_str_deprecated(ols_res):
    # this ran, with the label printed as it is
    with pytest.warns(FutureWarning, match="label of gleft that is not a str") as rec:
        text = str(summary_top(ols_res, title="T", gleft=[(1, ["a"])], gright=[]))
    assert rec[0].filename == __file__
    assert _row(text, "1") == ["1", "a"]


@pytest.mark.parametrize("use_t", [True, False])
def test_summary_params_options(ols_res, use_t):
    table = summary_params(ols_res, alpha=0.1, use_t=use_t, title="Params")
    lines = str(table).splitlines()
    stat, prob = ("t", "P>|t|") if use_t else ("z", "P>|z|")
    assert lines[0].strip() == "Params"
    assert lines[2].split() == ["coef", "std", "err", stat, prob, "[0.05", "0.95]"]
    conf_int = ols_res.conf_int(0.1)
    for i, name in enumerate(ols_res.model.exog_names):
        assert _row(table, name)[1:] == [
            f"{ols_res.params[i]:.4f}",
            f"{ols_res.bse[i]:.3f}",
            f"{ols_res.tvalues[i]:.3f}",
            f"{ols_res.pvalues[i]:.3f}",
            f"{conf_int[i, 0]:.3f}",
            f"{conf_int[i, 1]:.3f}",
        ]


def _warns_unused(name, func):
    return pytest.warns(
        FutureWarning,
        match=rf"The argument {name} of {func} has no effect.*after statsmodels 0\.18",
    )


@pytest.mark.parametrize("xname", [None, ["a", "b", "c"], ["a"]])
def test_summary_top_xname_deprecated(ols_res, xname):
    kwargs = {"title": "T", "gleft": [("Model:", None)], "gright": []}
    expected = str(summary_top(ols_res, **kwargs))
    with _warns_unused("xname", "summary_top") as rec:
        table = summary_top(ols_res, xname=xname, **kwargs)
    # the warning points at the caller, and the table does not change
    assert rec[0].filename == __file__
    assert str(table) == expected


def test_summary_top_without_xname(ols_res):
    # no warning without xname, and a results instance without params works
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        summary_top(ols_res, title="T", gleft=[("Model:", None)], gright=[])
        res = SimpleNamespace(model=SimpleNamespace())
        text = str(summary_top(res, title="T", gleft=[("Dep. Variable:", None)]))
    assert _row(text, "Dep.")[2:] == ["y"]


@pytest.mark.parametrize("yname", [None, "zz"])
def test_summary_params_yname_deprecated(ols_res, yname):
    expected = str(summary_params(ols_res))
    with _warns_unused("yname", "summary_params") as rec:
        table = summary_params(ols_res, yname=yname)
    assert rec[0].filename == __file__
    assert str(table) == expected


@pytest.mark.parametrize("yname", [None, "zz"])
def test_summary_params_frame_yname_deprecated(ols_res, yname):
    expected = summary_params_frame(ols_res)
    with _warns_unused("yname", "summary_params_frame") as rec:
        frame = summary_params_frame(ols_res, yname=yname)
    assert rec[0].filename == __file__
    pd.testing.assert_frame_equal(frame, expected)


@pytest.mark.parametrize("xname", [None, ["a", "b", "c"], ["q"]])
def test_summary_add_table_2cols_xname_deprecated(ols_res, xname):
    kwargs = {"title": "T", "gleft": [("Model:", None)], "gright": []}
    expected = Summary()
    expected.add_table_2cols(ols_res, **kwargs)
    smry = Summary()
    with _warns_unused("xname", "Summary.add_table_2cols") as rec:
        smry.add_table_2cols(ols_res, xname=xname, **kwargs)
    assert rec[0].filename == __file__
    assert smry.as_text() == expected.as_text()


def test_summary_tuple_results_none_and_names():
    # the callers that pass (None, params, ...) and the names of the parameters
    params = np.array([1.5, -0.25])
    tup = (None, params, np.array([0.5, 0.125]), np.array([3.0, -2.0]),
           np.array([0.01, 0.2]), np.array([[0.5, 2.5], [-0.5, 0.0]]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = summary_params(tup, xname=["a", "b"])
        frame = summary_params_frame(tup, xname=["a", "b"])
    assert _row(table, "a")[:3] == ["a", "1.5000", "0.500"]
    assert list(frame.index) == ["a", "b"]


def test_summary_params_2dflat_and_add_table_params_do_not_warn(mnl_res, ols_res):
    # the iolib callers do not pass the deprecated arguments
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        summary_params_2dflat(
            mnl_res, endog_names=["a", "b"], exog_names=["c", "u", "v"]
        )
        smry = Summary()
        smry.add_table_params(ols_res, yname="zz", xname=["a", "b", "c"])
        smry.add_table_params(mnl_res, yname=["a", "b"], xname=["c", "u", "v"])
        smry.add_table_2cols(ols_res, title="T", gleft=[("Model:", None)],
                             gright=[], yname="zz")


def test_summary_params_skip_header(ols_res):
    with_header = summary_params(ols_res)
    without = summary_params(ols_res, skip_header=True)
    assert len(without) == len(with_header) - 1
    assert "coef" in str(with_header)
    assert "coef" not in str(without)
    for name in ols_res.model.exog_names:
        assert _row(without, name) == _row(with_header, name)


def test_summary_params_tuple_and_default_names():
    params = np.array([1.5, -0.25])
    bse = np.array([0.5, 0.125])
    tvalues = np.array([3.0, -2.0])
    pvalues = np.array([0.01, 0.2])
    conf_int = np.array([[0.5, 2.5], [-0.5, 0.0]])
    _, tup = _stub_results(params, bse, tvalues, pvalues, conf_int)
    table = summary_params(tup)
    assert _row(table, "var_0") == [
        "var_0", "1.5000", "0.500", "3.000", "0.010", "0.500", "2.500"
    ]
    assert _row(table, "var_1") == [
        "var_1", "-0.2500", "0.125", "-2.000", "0.200", "-0.500", "0"
    ]


def test_summary_params_no_parameters():
    empty = np.empty(0)
    _, tup = _stub_results(empty, empty, empty, empty, np.empty((0, 2)))
    text = str(summary_params(tup))
    assert "No Model Parameters" in text
    assert "coef" not in text


def test_summary_params_frame(ols_res):
    frame = summary_params_frame(ols_res, alpha=0.1)
    assert list(frame.index) == list(ols_res.model.exog_names)
    assert list(frame.columns[:4]) == ["coef", "std err", "t", "P>|t|"]
    assert_allclose(frame.iloc[:, 0], ols_res.params, rtol=1e-12)
    assert_allclose(frame.iloc[:, 1], ols_res.bse, rtol=1e-12)
    assert_allclose(frame.iloc[:, 2], ols_res.tvalues, rtol=1e-12)
    assert_allclose(frame.iloc[:, 3], ols_res.pvalues, rtol=1e-12)
    assert_allclose(frame.iloc[:, 4:], ols_res.conf_int(0.1), rtol=1e-12)


def test_summary_params_frame_use_t_and_names(ols_res):
    frame = summary_params_frame(ols_res, xname=["a", "b", "c"], use_t=False)
    assert list(frame.index) == ["a", "b", "c"]
    assert list(frame.columns[:4]) == ["coef", "std err", "z", "P>|z|"]


def test_summary_params_frame_tuple():
    params = np.array([1.5, -0.25])
    bse = np.array([0.5, 0.125])
    tvalues = np.array([3.0, -2.0])
    pvalues = np.array([0.01, 0.2])
    conf_int = np.array([[0.5, 2.5], [-0.5, 0.0]])
    _, tup = _stub_results(params, bse, tvalues, pvalues, conf_int)
    frame = summary_params_frame(tup, xname=["a", "b"])
    assert list(frame.index) == ["a", "b"]
    assert_allclose(
        frame.to_numpy(),
        np.column_stack([params, bse, tvalues, pvalues, conf_int]),
        rtol=1e-12,
    )


# the function is deprecated on a branch that stacks on this one
_IGNORE_2D_DEPRECATION = "ignore:.*summary_params_2d is deprecated:FutureWarning"


def _two_by_two_stub():
    # equations in the rows of params, as summary_params_2d expects
    params = np.array([[1.5, -2.25], [0.75, 3.5]])
    bse = np.array([[0.5, 0.75], [0.25, 0.5]])
    tvalues = np.array([[3.0, -3.0], [3.0, 7.0]])
    model = SimpleNamespace(endog=np.array([0, 1, 2, 1, 0, 2]))
    return SimpleNamespace(model=model, params=params, bse=bse, tvalues=tvalues)


def _summary_params_2d(*args, **kwargs):
    with pytest.warns(FutureWarning, match="summary_params_2d is deprecated"):
        return summary_params_2d(*args, **kwargs)


def test_summary_params_2d_deprecated():
    res = _two_by_two_stub()
    with pytest.warns(FutureWarning, match="removed after statsmodels 0.18") as rec:
        summary_params_2d(res)
    # the warning points at the caller
    assert rec[0].filename == __file__


def test_summary_params_2d_defaults():
    res = _two_by_two_stub()
    table = _summary_params_2d(res)
    assert str(table).splitlines()[1].split() == ["var0", "var1"]
    # the equations are named after the outcomes without the first one
    assert _row(table, "endog_1") == ["endog_1", "1.5000", "-2.2500"]
    assert _row(table, "endog_2") == ["endog_2", "0.7500", "3.5000"]


def test_summary_params_2d_default_names_not_square():
    # one default name for each column of params, three exog and two equations
    res = _two_by_two_stub()
    res.params = np.column_stack([res.params, [1.0, 2.0]])
    table = _summary_params_2d(res)
    assert str(table).splitlines()[1].split() == ["var0", "var1", "var2"]
    assert _row(table, "endog_2") == ["endog_2", "0.7500", "3.5000", "2.0000"]


@pytest.mark.filterwarnings(_IGNORE_2D_DEPRECATION)
@pytest.mark.parametrize(
    "to_seq",
    [tuple, np.array, pd.Index, lambda v: pd.Series(v, index=[5, 7])],
    ids=["tuple", "ndarray", "Index", "Series"],
)
@pytest.mark.parametrize("extras", [None, "bse", ["bse"]])
def test_summary_params_2d_sequence_names(to_seq, extras):
    res = _two_by_two_stub()
    kwargs = {"extras": ["bse"] if extras is not None else None}
    expected = summary_params_2d(
        res, endog_names=["a", "b"], exog_names=["x", "y"], **kwargs
    )
    table = summary_params_2d(
        res,
        endog_names=to_seq(["a", "b"]),
        exog_names=to_seq(["x", "y"]),
        extras=extras,
    )
    assert str(table) == str(expected)
    assert _row(table, "b") == ["b", "0.7500", "3.5000"]


@pytest.mark.filterwarnings(_IGNORE_2D_DEPRECATION)
def test_summary_params_2d_extras_keep_case():
    res = _two_by_two_stub()
    res.stdErr = res.bse
    table = summary_params_2d(
        res, endog_names=["a", "b"], exog_names=["x", "y"], extras="stdErr"
    )
    assert _row(table, "(0.250)") == ["(0.250)", "(0.500)"]


@pytest.mark.filterwarnings(_IGNORE_2D_DEPRECATION)
@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"title": 3}, "title must be a string"),
        ({"extras": [3]}, "extras must be a string"),
        ({"extras": 3}, "iterable"),
    ],
)
def test_summary_params_2d_invalid_arguments(kwargs, match):
    with pytest.raises(TypeError, match=match):
        summary_params_2d(_two_by_two_stub(), **kwargs)


def test_summary_params_2d_extras():
    res = _two_by_two_stub()
    table = _summary_params_2d(
        res,
        extras=["bse", "tvalues"],
        endog_names=["a", "b"],
        exog_names=["x", "y"],
        title="Two equations",
    )
    lines = str(table).splitlines()
    assert lines[0].strip() == "Two equations"
    # the parameters, each followed by its extra rows, between the rules
    assert [ln.split() for ln in lines[2:-1] if not ln.startswith("-")] == [
        ["x", "y"],
        ["a", "1.5000", "-2.2500"],
        ["(0.500)", "(0.750)"],
        ["(3.000)", "(-3.000)"],
        ["b", "0.7500", "3.5000"],
        ["(0.250)", "(0.500)"],
        ["(3.000)", "(7.000)"],
    ]


def test_summary_params_2d_names_not_square():
    res = _two_by_two_stub()
    res.params = np.column_stack([res.params, [1.0, 2.0]])
    table = _summary_params_2d(res, endog_names=["a", "b"], exog_names=["x", "y", "z"])
    assert _row(table, "b") == ["b", "0.7500", "3.5000", "2.0000"]


@pytest.mark.parametrize("use_t", [True, False])
def test_summary_params_2dflat(mnl_res, use_t):
    exog_names = ["c", "u", "v"]
    tables, table_all = summary_params_2dflat(
        mnl_res, endog_names=["a", "b"], exog_names=exog_names, use_t=use_t
    )
    stat, prob = ("t", "P>|t|") if use_t else ("z", "P>|z|")
    assert len(tables) == 2
    conf_int = mnl_res.conf_int()
    for eq, (name, table) in enumerate(zip(["a", "b"], tables, strict=True)):
        assert table.title == name
        assert str(table).splitlines()[2].split() == [
            "coef", "std", "err", stat, prob, "[0.025", "0.975]"
        ]
        for i, xname in enumerate(exog_names):
            assert _row(table, xname)[1:] == [
                f"{mnl_res.params[i, eq]:.4f}",
                f"{mnl_res.bse[i, eq]:.3f}",
                f"{mnl_res.tvalues[i, eq]:.3f}",
                f"{mnl_res.pvalues[i, eq]:.3f}",
                f"{conf_int[eq][i, 0]:.3f}",
                f"{conf_int[eq][i, 1]:.3f}",
            ]
    # the merged table has the rows of both tables and a title row for each
    assert table_all.title is None
    text = str(table_all)
    assert len(table_all) == len(tables[0]) + len(tables[1])
    assert [_row(table_all, n)[0] for n in ["a", "b"]] == ["a", "b"]
    assert text.count("coef") == 2


def test_summary_params_2dflat_keep_headers(mnl_res):
    kwargs = {"endog_names": ["a", "b"], "exog_names": ["c", "u", "v"]}
    _, kept = summary_params_2dflat(mnl_res, keep_headers=True, **kwargs)
    _, blanked = summary_params_2dflat(mnl_res, keep_headers=False, **kwargs)
    assert str(kept).count("coef") == 2
    assert str(blanked).count("coef") == 1
    assert str(blanked).count("std err") == 1
    # the title of the second table is still there, in a blank header row
    assert _row(blanked, "b") == ["b"]
    assert _row(blanked, "c")[1:] == _row(kept, "c")[1:]


@pytest.mark.parametrize("endog_cols", [False, True])
def test_summary_params_2dflat_endog_cols_deprecated(mnl_res, endog_cols):
    kwargs = {"endog_names": ["a", "b"], "exog_names": ["c", "u", "v"]}
    _, expected = summary_params_2dflat(mnl_res, **kwargs)
    with pytest.warns(FutureWarning, match="endog_cols .* deprecated") as rec:
        _, table_all = summary_params_2dflat(mnl_res, endog_cols=endog_cols, **kwargs)
    # the warning points at the caller, the argument has no effect
    assert rec[0].filename == __file__
    assert str(table_all) == str(expected)


def test_summary_params_2dflat_wrong_names_length(mnl_res):
    with pytest.raises(ValueError, match="endog_names has wrong length"):
        summary_params_2dflat(mnl_res, endog_names=["a"], exog_names=["c", "u", "v"])


@pytest.mark.parametrize(
    "to_seq",
    [tuple, np.array, pd.Index, lambda v: pd.Series(v, index=[5, 7])],
    ids=["tuple", "ndarray", "Index", "Series"],
)
def test_summary_params_2dflat_sequence_names(mnl_res, to_seq):
    # the names are used as given, not only if they are in a list
    exog_names = ["c", "u", "v"]
    tables, table_all = summary_params_2dflat(
        mnl_res, endog_names=to_seq(["first", "second"]), exog_names=exog_names
    )
    assert [t.title for t in tables] == ["first", "second"]
    lines = str(table_all).splitlines()
    assert [ln.split()[0] for ln in lines if "coef" in ln] == ["first", "second"]
    expected = summary_params_2dflat(
        mnl_res, endog_names=["first", "second"], exog_names=exog_names
    )[1]
    assert str(table_all) == str(expected)


def test_summary_params_2dflat_default_names(mnl_res):
    exog_names = ["c", "u", "v"]
    tables, table_all = summary_params_2dflat(mnl_res, exog_names=exog_names)
    assert [t.title for t in tables] == ["endog_1", "endog_2"]
    expected = summary_params_2dflat(
        mnl_res, endog_names=["endog_1", "endog_2"], exog_names=exog_names
    )[1]
    assert str(table_all) == str(expected)


@pytest.mark.parametrize(
    "to_seq",
    [tuple, np.array, pd.Index, lambda v: pd.Series(v, index=[5, 7, 9])],
    ids=["tuple", "ndarray", "Index", "Series"],
)
def test_summary_params_2dflat_sequence_exog_names(mnl_res, to_seq):
    kwargs = {"endog_names": ["a", "b"]}
    _, expected = summary_params_2dflat(mnl_res, exog_names=["c", "u", "v"], **kwargs)
    _, table_all = summary_params_2dflat(
        mnl_res, exog_names=to_seq(["c", "u", "v"]), **kwargs
    )
    assert str(table_all) == str(expected)


def test_summary_params_2dflat_options(mnl_res):
    kwargs = {"endog_names": ["a", "b"], "exog_names": ["c", "u", "v"]}
    _, as_float = summary_params_2dflat(mnl_res, alpha=0.1, **kwargs)
    _, as_int = summary_params_2dflat(mnl_res, alpha=np.float32(0.1), **kwargs)
    assert "[0.05" in str(as_float)
    assert "0.95]" in str(as_float)
    assert str(as_int).count("[0.05") == 2
    _, no_t = summary_params_2dflat(mnl_res, use_t=np.bool_(False), **kwargs)
    assert "P>|z|" in str(no_t)
    _, blanked = summary_params_2dflat(mnl_res, keep_headers=0, **kwargs)
    assert str(blanked).count("coef") == 1


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"alpha": "0.05"}, "alpha must be float_like"),
        ({"alpha": [0.05, 0.1]}, "alpha must be float_like"),
        ({"exog_names": "c"}, "xnames and params"),
    ],
)
def test_summary_params_2dflat_invalid_arguments(mnl_res, kwargs, match):
    kwargs = {"endog_names": ["a", "b"], **kwargs}
    with pytest.raises((TypeError, ValueError), match=match):
        summary_params_2dflat(mnl_res, **kwargs)


@pytest.mark.parametrize("name", ["use_t", "keep_headers"])
def test_summary_params_2dflat_flag_not_bool(mnl_res, name):
    # the validation helper deprecates what is only convertible to a bool
    kwargs = {"endog_names": ["a", "b"], "exog_names": ["c", "u", "v"], name: "no"}
    with pytest.warns(FutureWarning, match=name):
        summary_params_2dflat(mnl_res, **kwargs)


@pytest.mark.parametrize("endog_names", [["a", "b"], ["a", "b", "c"], None])
def test_summary_params_2dflat_1d_params(ols_res, endog_names):
    # 1-d params (three parameters) are not equations in columns, whatever the
    # number of names; the length check and the loop over the equations
    # raised IndexError or TypeError for them
    with pytest.raises(ValueError, match="params has to be 2d"):
        summary_params_2dflat(ols_res, endog_names=endog_names)


def _stub_tables():
    params = [np.array([1.5, -0.25]), np.array([0.5, 2.0])]
    bse = [np.array([0.5, 0.125]), np.array([0.5, 0.5])]
    tvalues = [np.array([3.0, -2.0]), np.array([1.0, 4.0])]
    pvalues = [np.array([0.01, 0.2]), np.array([0.3, 0.001])]
    conf_int = [np.array([[0.5, 2.5], [-0.5, 0.0]]),
                np.array([[-0.5, 1.5], [1.0, 3.0]])]
    return params, bse, tvalues, pvalues, conf_int


def _make_tables(skip_header):
    tables = []
    for i, args in enumerate(zip(*_stub_tables(), strict=True)):
        stub, tup = _stub_results(*args)
        tables.append(
            summary_params(tup, xname=["a", "b"], skip_header=skip_header,
                           title=f"eq{i + 1}")
        )
    return tables


def test_table_extend_headers():
    tables = _make_tables(skip_header=False)
    text_before = [str(t) for t in tables]
    merged = table_extend(tables)
    assert merged.title is None
    lines = str(merged).splitlines()
    # the titles replace the empty first header cell of each table
    assert [ln.split()[0] for ln in lines if "coef" in ln] == ["eq1", "eq2"]
    assert _row(merged, "a") == _row(tables[0], "a")
    assert len(merged) == len(tables[0]) + len(tables[1])
    # a rule separates the tables, below the last row of the first one
    i = next(i for i, ln in enumerate(lines) if ln.startswith("b "))
    assert set(lines[i + 1].strip()) == {"-"}
    # the input tables are not changed
    assert [str(t) for t in tables] == text_before


def test_table_extend_keep_headers_false():
    tables = _make_tables(skip_header=False)
    merged = table_extend(tables, keep_headers=False)
    text = str(merged)
    assert text.count("coef") == 1
    assert text.count("std err") == 1
    assert [ln.split() for ln in text.splitlines() if "eq" in ln] == [
        ["eq1", "coef", "std", "err", "t", "P>|t|", "[0.025", "0.975]"],
        ["eq2"],
    ]


def test_table_extend_without_headers():
    tables = _make_tables(skip_header=True)
    merged = table_extend(tables)
    text = str(merged)
    assert "coef" not in text
    assert "eq1" not in text
    assert len(merged) == 4
    assert [_row(merged, n)[0] for n in "ab"] == ["a", "b"]


def test_summary_return_text():
    tables = _make_tables(skip_header=False)
    out = summary_return(tables, return_fmt="text")
    expected = str(tables[0]).splitlines()[:-1] + str(tables[1]).splitlines()
    assert out.splitlines() == expected
    # default format
    assert summary_return(tables) == out


def test_summary_return_tables():
    tables = _make_tables(skip_header=False)
    assert summary_return(tables, return_fmt="tables") is tables


def test_summary_return_csv():
    tables = _make_tables(skip_header=False)
    out = summary_return(tables, return_fmt="csv")
    assert out == tables[0].as_csv() + "\n" + tables[1].as_csv()
    assert "a,    1.5000,    0.500,    3.000, 0.010,    0.500,    2.500" in out


def test_summary_return_latex():
    tables = _make_tables(skip_header=False)
    out = summary_return(tables, return_fmt="latex")
    # a single tabular with the rows of both tables, tables are not changed
    assert out.count(r"\begin{tabular}") == 1
    assert out.count(r"\textbf{a}") == 2
    assert out.count(r"\textbf{b}") == 2
    assert len(tables[0]) == 3


def test_summary_return_html():
    tables = _make_tables(skip_header=False)
    out = summary_return(tables, return_fmt="html")
    assert out.count('<table class="simpletable">') == 2
    assert out.count("<caption>") == 2
    assert out == tables[0].as_html() + "\n" + tables[1].as_html()


def test_summary_return_unknown_format():
    tables = _make_tables(skip_header=False)
    with pytest.raises(ValueError, match="available output formats"):
        summary_return(tables, return_fmt="markdown")


class TestSummaryLatex:
    def test__repr_latex_(self):
        desired = r"""
\begin{center}
\begin{tabular}{lcccccc}
\toprule
               & \textbf{coef} & \textbf{std err} & \textbf{t} & \textbf{P$> |$t$|$} & \textbf{[0.025} & \textbf{0.975]}  \\
\midrule
\textbf{const} &       7.2248  &        0.866     &     8.346  &         0.000        &        5.406    &        9.044     \\
\textbf{x1}    &      -0.6609  &        0.177     &    -3.736  &         0.002        &       -1.033    &       -0.289     \\
\bottomrule
\end{tabular}
\end{center}
"""
        x = [1, 5, 7, 3, 5, 5, 8, 3, 3, 4, 6, 4, 2, 7, 4, 2, 1, 9, 2, 6]
        x = add_constant(x)
        y = [6, 4, 2, 7, 4, 2, 1, 9, 2, 6, 1, 5, 7, 3, 5, 5, 8, 3, 3, 4]
        reg = OLS(y, x).fit()

        actual = reg.summary().tables[1]._repr_latex_()
        actual = f"\n{actual}\n"
        assert_equal(actual, desired)


def test_summary_add_table_2cols(ols_res, fixed_time):
    smry = Summary()
    smry.add_table_2cols(
        ols_res,
        title="Top",
        gleft=[("Model:", None)],
        gright=[("Time:", None)],
    )
    assert len(smry.tables) == 1
    text = smry.as_text()
    assert re.search(r"Model:\s+OLS\s+Time:\s+03:04:05", text)


def test_summary_add_table_params_1d(ols_res):
    smry = Summary()
    smry.add_table_params(ols_res, xname=["a", "b", "c"], alpha=0.1, use_t=False)
    assert len(smry.tables) == 1
    table = smry.tables[0]
    assert str(table).splitlines()[1].split() == [
        "coef", "std", "err", "z", "P>|z|", "[0.05", "0.95]"
    ]
    assert [_row(table, n)[0] for n in "abc"] == ["a", "b", "c"]
    assert _row(table, "b")[1] == f"{ols_res.params[1]:.4f}"


def test_summary_add_table_params_2d(mnl_res):
    smry = Summary()
    smry.add_table_params(
        mnl_res, yname=["a", "b"], xname=["c", "u", "v"], alpha=0.1, use_t=False
    )
    _, expected = summary_params_2dflat(
        mnl_res, endog_names=["a", "b"], exog_names=["c", "u", "v"], alpha=0.1,
        use_t=False
    )
    assert str(smry.tables[0]) == str(expected)
    conf_int = mnl_res.conf_int(0.1)
    tokens = _row(smry.tables[0], "u")
    assert tokens[1:3] == [f"{mnl_res.params[1, 0]:.4f}", f"{mnl_res.bse[1, 0]:.3f}"]
    assert tokens[5:7] == [f"{conf_int[0][1, 0]:.3f}", f"{conf_int[0][1, 1]:.3f}"]
    assert str(smry.tables[0]).splitlines()[1].split() == [
        "a", "coef", "std", "err", "z", "P>|z|", "[0.05", "0.95]"
    ]


def test_summary_add_table_params_params_not_1d_or_2d():
    res = SimpleNamespace(params=np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="params has to be 1d or 2d"):
        Summary().add_table_params(res)


@pytest.fixture
def smry_with_extra(ols_res):
    smry = Summary()
    smry.add_table_params(ols_res)
    smry.add_extra_txt(["line one", "line two"])
    return smry


def test_summary_extra_txt_text(smry_with_extra):
    assert smry_with_extra.extra_txt == "line one\nline two"
    text = smry_with_extra.as_text()
    assert text.endswith("\n\nline one\nline two")
    assert str(smry_with_extra) == text
    assert text.startswith(str(smry_with_extra.tables[0]).splitlines()[0])


@pytest.mark.parametrize(
    "etext, expected",
    [
        ("abc", "abc"),
        ("Two Words", "Two Words"),
        (["abc"], "abc"),
        (("a", "b"), "a\nb"),
        (np.array(["a", "bc"]), "a\nbc"),
        ([], ""),
    ],
)
def test_summary_add_extra_txt_str_is_one_line(etext, expected):
    smry = Summary()
    smry.add_extra_txt(etext)
    assert smry.extra_txt == expected


@pytest.mark.parametrize("etext", [None, 3, ["a", 3], [["a", "b"]]])
def test_summary_add_extra_txt_not_str(etext):
    with pytest.raises(TypeError):
        Summary().add_extra_txt(etext)


def test_summary_extra_txt_latex(smry_with_extra):
    latex = smry_with_extra.as_latex()
    assert latex.endswith("\n\nline one \\newline\n line two")
    assert latex.startswith("\\begin{center}")
    assert smry_with_extra._repr_latex_() == latex


def test_summary_extra_txt_csv(smry_with_extra):
    csv = smry_with_extra.as_csv()
    assert csv.endswith("\n\nline one\nline two")
    assert csv.count("\n") > 3


def test_summary_extra_txt_html(smry_with_extra):
    html = smry_with_extra.as_html()
    assert html.endswith("</table><br/><br/>line one<br/>line two")
    assert html.startswith('<table class="simpletable">')
    assert smry_with_extra._repr_html_() == html


@pytest.mark.parametrize(
    "method, fmt",
    [("as_text", "text"), ("as_latex", "latex"), ("as_csv", "csv"),
     ("as_html", "html")],
)
def test_summary_without_extra_txt(ols_res, method, fmt):
    smry = Summary()
    smry.add_table_params(ols_res)
    smry.add_table_params(ols_res, xname=["a", "b", "c"])
    assert smry.extra_txt is None
    # only the tables, nothing is appended
    assert getattr(smry, method)() == summary_return(smry.tables, return_fmt=fmt)


@pytest.mark.parametrize("fmt", ["text", "csv", "latex", "html"])
def test_summary_return_no_tables(fmt):
    assert summary_return([], return_fmt=fmt) == ""


def test_summary_return_no_tables_formats():
    assert summary_return([], return_fmt="tables") == []
    with pytest.raises(ValueError, match="available output formats"):
        summary_return([], return_fmt="markdown")


def test_table_extend_no_tables():
    with pytest.raises(ValueError, match="at least one table"):
        table_extend([])


@pytest.mark.parametrize("method", ["as_text", "as_latex", "as_csv", "as_html"])
def test_summary_no_tables(method):
    smry = Summary()
    assert getattr(smry, method)() == ""
    assert str(smry) == ""
    smry.add_extra_txt(["line one", "line two"])
    # only the extra text is left
    assert getattr(smry, method)().endswith("line two")
    assert "line one" in getattr(smry, method)()


def test_summary_repr(ols_res):
    smry = Summary()
    smry.add_table_params(ols_res)
    text = repr(smry)
    assert text.startswith("<class 'statsmodels.iolib.summary.Summary'>\n\"\"\"\n")
    assert text.endswith('\n"""')
    assert str(smry) in text


def test_summary_as_csv_and_as_html():
    # as_csv()/as_html() are exported as part of iolib.summary.Summary but,
    # unlike as_text() and as_latex() above, had no test coverage at all.
    rs = np.random.RandomState(0)
    y = rs.standard_normal(50)
    x = add_constant(rs.standard_normal((50, 2)))
    res = OLS(y, x).fit()
    summary = res.summary()

    csv = summary.as_csv()
    assert "OLS Regression Results" in csv
    assert "R-squared" in csv
    # csv formatting replaces the fixed-width padding with comma separators
    assert csv.count(",") > summary.as_text().count(",")

    html = summary.as_html()
    assert html.startswith('<table class="simpletable">')
    assert "OLS Regression Results" in html
    assert "R-squared" in html
    assert html.count("<table") == len(summary.tables)


@pytest.mark.parametrize("title", [False, np.False_, 0, 0.0])
def test_summary_title_false_deprecated(ols_res, title):
    expected = str(ols_res.summary(title=""))
    with pytest.warns(FutureWarning, match=r'Pass title=""'):
        res = str(ols_res.summary(title=title))
    # the date and time of the two summaries may differ
    assert len(res.splitlines()) == len(expected.splitlines())
    assert res.splitlines()[0] == expected.splitlines()[0]
    assert "Regression Results" not in res


@pytest.mark.filterwarnings(_IGNORE_2D_DEPRECATION)
def test_summary_params_2d_title_false_deprecated():
    res = _two_by_two_stub()
    expected = str(summary_params_2d(res, title=""))
    with pytest.warns(FutureWarning, match=r'Pass title=""'):
        table = summary_params_2d(res, title=False)
    assert str(table) == expected


@pytest.mark.filterwarnings(_IGNORE_2D_DEPRECATION)
@pytest.mark.parametrize("view", ["keys", "values"])
@pytest.mark.parametrize(
    "name, error", [("endog_names", "ValueError"), ("exog_names", "AttributeError")]
)
def test_summary_params_2d_names_view_deprecated(view, name, error):
    res = _two_by_two_stub()
    mapping = {"a": 0, "b": 1} if view == "keys" else {0: "a", 1: "b"}
    expected = str(summary_params_2d(res, **{name: ["a", "b"]}))
    with pytest.warns(FutureWarning, match=f"as {name} are deprecated.*{error}"):
        table = summary_params_2d(res, **{name: getattr(mapping, view)()})
    assert str(table) == expected


@pytest.mark.parametrize("view", ["keys", "values"])
def test_summary_params_2dflat_exog_names_view_deprecated(mnl_res, view):
    names = ["c", "u", "v"]
    if view == "keys":
        given = dict.fromkeys(names).keys()
    else:
        given = dict(enumerate(names)).values()
    _, expected = summary_params_2dflat(mnl_res, exog_names=names)
    with pytest.warns(FutureWarning, match="as exog_names are deprecated"):
        _, table = summary_params_2dflat(mnl_res, exog_names=given)
    assert str(table) == str(expected)
