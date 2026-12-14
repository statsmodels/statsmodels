from statsmodels.compat.pandas import MONTH_END, QUARTER_END

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest

from statsmodels.base.data import (
    FormulaicData,
    ModelData,
    PandasData,
    PatsyData,
    handle_data,
    handle_data_class_factory,
)
from statsmodels.formula._manager import HAVE_FORMULAIC, HAVE_PATSY, FormulaManager
from statsmodels.graphics.tsaplots import month_plot, quarter_plot
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import data


def _without_freq(index):
    # the same dates without a freq, so that the frequency must be inferred
    return pd.DatetimeIndex(index.tolist())


@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "plot, index",
    [
        pytest.param(
            month_plot,
            pd.date_range("2000-01-01", periods=36, freq="MS"),
            id="month-start",
        ),
        pytest.param(
            month_plot,
            pd.date_range("2000-01-31", periods=36, freq=MONTH_END),
            id="month-end",
        ),
        pytest.param(
            month_plot,
            _without_freq(pd.date_range("2000-01-01", periods=36, freq="MS")),
            id="month-inferred",
        ),
        pytest.param(
            month_plot,
            pd.period_range("2000-01", periods=36, freq="M"),
            id="month-period",
        ),
        pytest.param(
            quarter_plot,
            pd.date_range("2000-01-01", periods=36, freq="QS"),
            id="quarter-start",
        ),
        pytest.param(
            quarter_plot,
            pd.date_range("2000-03-31", periods=36, freq=QUARTER_END),
            id="quarter-end",
        ),
        pytest.param(
            quarter_plot,
            _without_freq(pd.date_range("2000-01-01", periods=36, freq="QS")),
            id="quarter-inferred",
        ),
        pytest.param(
            quarter_plot,
            pd.period_range("2000Q1", periods=36, freq="Q"),
            id="quarter-period",
        ),
    ],
)
def test_check_period_index_accepts(plot, index, close_figures):
    # month_plot and quarter_plot check the frequency of the index of x with
    # _check_period_index before they plot one line per season, at its mean
    rng = np.random.default_rng(20261127)
    x = pd.Series(10.0 + rng.standard_normal(index.shape[0]), index=index)
    fig = plot(x)
    season = index.month if plot is month_plot else index.quarter
    expected = x.groupby(np.asarray(season)).mean()
    means = [coll.get_segments()[0][0, 1] for coll in fig.axes[0].collections]
    assert_allclose(means, expected.to_numpy(), rtol=1e-12)


@pytest.mark.parametrize(
    "plot, index, match",
    [
        pytest.param(
            month_plot,
            pd.RangeIndex(36),
            "The index must be a DatetimeIndex or PeriodIndex",
            id="month-range-index",
        ),
        pytest.param(
            month_plot,
            pd.date_range("2000-01-01", periods=36, freq="QS"),
            "Expected frequency M. Got QS",
            id="month-quarterly",
        ),
        pytest.param(
            month_plot,
            pd.date_range("2000-01-01", periods=36, freq="2MS"),
            "Expected frequency M. Got 2MS",
            id="month-bimonthly",
        ),
        pytest.param(
            month_plot,
            _without_freq(pd.date_range("2000-01-01", periods=36, freq="D")),
            "Expected frequency M. Got D",
            id="month-daily-inferred",
        ),
        pytest.param(
            quarter_plot,
            pd.period_range("2000-01", periods=36, freq="M"),
            "Expected frequency Q. Got M",
            id="quarter-monthly-period",
        ),
        # no frequency can be inferred from irregular dates
        pytest.param(
            month_plot,
            pd.DatetimeIndex(["2000-01-01", "2000-02-03", "2000-05-01", "2000-05-02"]),
            "Expected frequency M. Got None",
            id="month-irregular",
        ),
        pytest.param(
            quarter_plot,
            pd.DatetimeIndex(["2000-01-01", "2000-04-01", "2000-10-01", "2001-04-01"]),
            "Expected frequency Q. Got None",
            id="quarter-irregular",
        ),
    ],
)
def test_check_period_index_rejects(plot, index, match):
    x = pd.Series(np.arange(index.shape[0], dtype=float), index=index)
    with pytest.raises(ValueError, match=match):
        plot(x)


INTERPRET_DATA_DEPRECATED = "ignore:interpret_data is deprecated:FutureWarning"


def test_interpret_data_deprecated():
    with pytest.warns(
        FutureWarning, match="interpret_data is deprecated"
    ) as record:
        data.interpret_data(np.zeros((5, 3)))
    # the warning points at the caller
    assert record[0].filename == __file__


@pytest.mark.filterwarnings(INTERPRET_DATA_DEPRECATED)
def test_missing_data_pandas():
    """
    Fixes GH: #144
    """
    rs = np.random.RandomState(89099431)
    X = rs.random((10, 5))
    X[1, 2] = np.nan
    df = pd.DataFrame(X)
    vals, cnames, rnames = data.interpret_data(df)
    np.testing.assert_equal(rnames.tolist(), [0, 2, 3, 4, 5, 6, 7, 8, 9])


@pytest.mark.filterwarnings(INTERPRET_DATA_DEPRECATED)
def test_dataframe():
    rs = np.random.RandomState(89099431)
    X = rs.random((10, 5))
    df = pd.DataFrame(X)
    vals, cnames, rnames = data.interpret_data(df)
    np.testing.assert_equal(vals, df.values)
    np.testing.assert_equal(rnames.tolist(), df.index.tolist())
    np.testing.assert_equal(cnames, df.columns.tolist())


@pytest.mark.filterwarnings(INTERPRET_DATA_DEPRECATED)
@pytest.mark.parametrize(
    "colnames, expected",
    [(None, ["Y_0", "Y_1", "Y_2"]), (("a", "b", "c"), ["a", "b", "c"])],
)
def test_interpret_data_ndarray(colnames, expected):
    rng = np.random.default_rng(89099431)
    x = rng.standard_normal((5, 3))
    rownames = list("vwxyz")
    vals, cnames, rnames = data.interpret_data(x, colnames, rownames)
    # the values are passed through, not computed
    assert_equal(vals, x)
    assert isinstance(cnames, list)
    assert cnames == expected
    assert rnames is rownames


@pytest.mark.filterwarnings(INTERPRET_DATA_DEPRECATED)
@pytest.mark.parametrize(
    "colnames, rownames, match",
    [
        pytest.param(["a", "b"], None, "length of colnames", id="colnames"),
        pytest.param(None, list("wxyz"), "length of rownames", id="rownames"),
    ],
)
def test_interpret_data_length_mismatch(colnames, rownames, match):
    with pytest.raises(ValueError, match=match):
        data.interpret_data(np.zeros((5, 3)), colnames, rownames)


def test_struct_to_ndarray():
    rng = np.random.default_rng(1203)
    a = rng.standard_normal(4)
    b = rng.standard_normal(4)
    arr = np.empty(4, dtype=[("a", np.float64), ("b", np.float64)])
    arr["a"] = a
    arr["b"] = b
    out = data.struct_to_ndarray(arr)
    assert type(out) is np.ndarray
    # a view of the fields as columns, so the values are not computed
    assert_equal(out, np.column_stack([a, b]))
    assert np.shares_memory(out, arr)


@pytest.mark.parametrize(
    "dtypes",
    [
        pytest.param((np.int64, np.int64), id="int64"),
        pytest.param((np.int64, np.float64), id="int64-float64"),
        pytest.param((np.float32, np.float32), id="float32"),
    ],
)
def test_struct_to_ndarray_converts(dtypes):
    a = np.array([1, 2, 3, 5])
    b = np.array([-4, 0, 7, 9])
    arr = np.empty(4, dtype=[("a", dtypes[0]), ("b", dtypes[1])])
    arr["a"] = a
    arr["b"] = b
    out = data.struct_to_ndarray(arr)
    assert out.dtype == np.float64
    # small integers are exact in every dtype here
    assert_equal(out, np.column_stack([a, b]).astype(np.float64))


@pytest.mark.parametrize("structured", ["endog", "exog"])
def test_struct_int_ols(structured):
    # a structured array of int64 fields gives the same fit as plain arrays
    rng = np.random.default_rng(20261127)
    y = rng.integers(0, 10, size=20, dtype=np.int64)
    xvar = rng.integers(-5, 5, size=20, dtype=np.int64)
    x = np.column_stack([np.ones(20), xvar])
    expected = np.linalg.lstsq(x, y.astype(np.float64), rcond=None)[0]
    if structured == "endog":
        endog = np.empty(20, dtype=[("y", np.int64)])
        endog["y"] = y
        exog = x
    else:
        endog = y.astype(np.float64)
        exog = np.empty(20, dtype=[("const", np.int64), ("x", np.int64)])
        exog["const"] = 1
        exog["x"] = xvar
    res = OLS(endog, exog).fit()
    assert_allclose(res.params, expected, rtol=1e-10)


def test_formula_engine_use_detection_577():
    rs = np.random.RandomState(89099431)
    x = rs.random((10, 2))
    df = pd.DataFrame(x, columns=["var1", "var2"])
    from statsmodels.formula._manager import FormulaManager

    mgr = FormulaManager()
    if mgr.engine == "patsy":
        test_func = data._is_using_patsy
    else:
        test_func = data._is_using_formulaic
    endog = mgr.get_matrices("var1 - 1", df, pandas=False)
    assert test_func(endog, None)

    exog = mgr.get_matrices("var2 - 1", df, pandas=False)
    assert test_func(endog, exog)


def _formula_matrices(engine):
    df = pd.DataFrame({"y": [1.0, 2.0, 4.0, 3.0], "x": [0.5, 1.5, 2.0, 3.5]})
    mgr = FormulaManager(engine)
    endog = mgr.get_matrices("y - 1", df, pandas=False)
    return endog, mgr.get_matrices("x", df, pandas=False)


@pytest.mark.parametrize(
    "make, klass",
    [
        pytest.param(
            lambda: (np.ones(4), np.ones((4, 2))), ModelData, id="ndarray-ndarray"
        ),
        pytest.param(lambda: (np.ones(4), None), ModelData, id="ndarray-none"),
        pytest.param(lambda: (pd.Series(np.ones(4)), None), PandasData, id="series"),
        pytest.param(
            lambda: (np.ones(4), pd.DataFrame(np.ones((4, 2)))),
            PandasData,
            id="ndarray-dataframe",
        ),
        pytest.param(
            lambda: _formula_matrices("patsy"),
            PatsyData,
            id="patsy",
            marks=pytest.mark.skipif(not HAVE_PATSY, reason="patsy required"),
        ),
        pytest.param(
            lambda: _formula_matrices("formulaic"),
            FormulaicData,
            id="formulaic",
            marks=pytest.mark.skipif(not HAVE_FORMULAIC, reason="formulaic required"),
        ),
        # neither is an ndarray or a pandas Series or DataFrame, and both have
        # __array__
        pytest.param(
            lambda: (pd.Index([1.0, 2.0, 4.0, 3.0]), np.ones((4, 2))),
            ModelData,
            id="index-ndarray",
        ),
        # the last check is isinstance, for an ndarray subclass alone
        pytest.param(
            lambda: (np.ma.masked_array([1.0, 2.0, 4.0, 3.0]), None),
            ModelData,
            id="masked-none",
        ),
    ],
)
def test_handle_data_class_factory(make, klass):
    endog, exog = make()
    assert handle_data_class_factory(endog, exog) is klass
    mdata = handle_data(endog, exog)
    assert type(mdata) is klass
    # the values are converted, not computed
    assert_equal(mdata.endog, np.asarray(endog).squeeze())
    if exog is not None:
        assert_equal(mdata.exog, np.asarray(exog))


def test_as_array_with_name_series():
    s = pd.Series([1], name="hello")
    arr, name = data._as_array_with_name(s, "not_used")
    np.testing.assert_array_equal(np.array([1]), arr)
    assert name == "hello"


def test_as_array_with_name_array():
    arr, name = data._as_array_with_name(np.array([1]), "default")
    np.testing.assert_array_equal(np.array([1]), arr)
    assert name == "default"


@pytest.mark.polars
def test_handle_data_polars():
    pl = pytest.importorskip("polars")
    rng = np.random.default_rng(5543)
    y = rng.standard_normal(6)
    x = rng.standard_normal((6, 2))
    endog = pl.Series("y", y)
    exog = pl.DataFrame({"a": x[:, 0], "b": x[:, 1]})
    mdata = handle_data(endog, exog)
    # polars input is converted to pandas
    assert type(mdata) is PandasData
    assert_equal(mdata.endog, y)
    assert_equal(mdata.exog, x)
    assert mdata.ynames == "y"
    assert mdata.xnames == ["a", "b"]
