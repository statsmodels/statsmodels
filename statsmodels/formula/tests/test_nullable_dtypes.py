"""
Formulas with pandas data of nullable dtypes, issue #12267

pandas dtypes that hold missing values as ``pd.NA`` (``Float64``, ``Int64``,
``boolean``, the pyarrow dtypes, ...) give, with both formula engines, the
results of their NumPy dtype in columns without missing values, and the
results of float64 data with NaN in the same places in the other columns.
"""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pandas as pd
import pytest

import statsmodels.formula
from statsmodels.formula._manager import HAVE_FORMULAIC, HAVE_PATSY
import statsmodels.formula.api as smf
from statsmodels.formula.formulatools import handle_formula_data

if HAVE_PATSY:
    from patsy import PatsyError

ENGINES = (["patsy"] if HAVE_PATSY else []) + (["formulaic"] if HAVE_FORMULAIC else [])
MODELS = {
    "ols": (smf.ols, "y ~ x1 + x2"),
    "glm": (smf.glm, "y ~ x1 + x2"),
    "logit": (smf.logit, "yb ~ x1 + x2"),
    "mnlogit": (smf.mnlogit, "g ~ x1 + x2"),
}


@pytest.fixture(params=ENGINES)
def engine(request, monkeypatch):
    monkeypatch.setattr(statsmodels.formula.options, "formula_engine", request.param)
    return request.param


@pytest.fixture
def data():
    rng = np.random.default_rng(12267)
    nobs = 40
    data = pd.DataFrame(
        {
            "y": rng.integers(0, 10, size=nobs).astype(float),
            "x1": rng.integers(0, 10, size=nobs).astype(float),
            "x2": rng.integers(0, 10, size=nobs).astype(float),
            "g": rng.integers(0, 3, size=nobs).astype(float),
        },
        index=np.arange(100, 100 + nobs),
    )
    data["yb"] = (data["y"] > 4).astype(float)
    data.iloc[[3, 17], 1] = np.nan
    data.iloc[[8], 0] = np.nan
    data.iloc[[25], 3] = np.nan
    data.iloc[[30], 4] = np.nan
    return data


def numpy_data(data, nullable_dtype):
    """
    The NumPy data that ``data.astype(nullable_dtype)`` is used as

    The columns without missing values get the NumPy dtype of the nullable
    dtype, and the other columns stay float64 with NaN.
    """
    numpy_dtype = pd.api.types.pandas_dtype(nullable_dtype).numpy_dtype
    complete = [col for col in data if not data[col].hasnans]
    return data.astype(dict.fromkeys(complete, numpy_dtype))


@pytest.mark.thread_unsafe(reason="changes the global formula engine")
@pytest.mark.parametrize("model", list(MODELS))
def test_from_formula(engine, data, nullable_dtype, model):
    func, formula = MODELS[model]
    expected = func(formula, numpy_data(data, nullable_dtype))
    result = func(formula, data.astype(nullable_dtype))
    assert_allclose(result.endog, expected.endog, rtol=1e-12)
    assert_allclose(result.exog, expected.exog, rtol=1e-12)
    assert result.exog_names == expected.exog_names
    assert list(result.data.row_labels) == list(expected.data.row_labels)


@pytest.mark.thread_unsafe(reason="changes the global formula engine")
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("formula", ["y ~ x1 + x2", "y ~ C(g) + x2"])
def test_ols_fit(engine, data, nullable_dtype, formula, missing):
    if not missing:
        data = data.fillna(1.0)
    expected = smf.ols(formula, numpy_data(data, nullable_dtype)).fit()
    result = smf.ols(formula, data.astype(nullable_dtype)).fit()
    assert_allclose(result.params, expected.params, rtol=1e-12)
    names = list(result.params.index)
    assert names == list(expected.params.index)
    assert result.nobs == expected.nobs
    if "C(g)" in formula:
        # Named as the levels of integer data, or of float64 data with NaN
        kind = pd.api.types.pandas_dtype(nullable_dtype).kind
        integer = kind in "iu" and not missing
        assert ("C(g)[T.1]" if integer else "C(g)[T.1.0]") in names


@pytest.mark.thread_unsafe(reason="changes the global formula engine")
def test_missing_raise(engine, data, nullable_dtype):
    error = PatsyError if engine == "patsy" else ValueError
    with pytest.raises(error, match=r"missing values|null values"):
        smf.ols("y ~ x1 + x2", data, missing="raise")
    with pytest.raises(error, match=r"missing values|null values"):
        smf.ols("y ~ x1 + x2", data.astype(nullable_dtype), missing="raise")


@pytest.mark.thread_unsafe(reason="changes the global formula engine")
@pytest.mark.parametrize("fit_nullable", [False, True])
def test_predict(engine, data, nullable_dtype, fit_nullable):
    fit_data = data.astype(nullable_dtype) if fit_nullable else data
    res = smf.ols("y ~ C(g) + x1 + x2", fit_data).fit()
    expected_data = numpy_data(data, nullable_dtype)
    expected = res.predict(expected_data)
    result = res.predict(data.astype(nullable_dtype))
    assert np.isnan(expected).sum() == 3
    assert_allclose(result, expected, rtol=1e-12)
    assert result.index.equals(expected.index)
    expected = res.get_prediction(expected_data).summary_frame()
    result = res.get_prediction(data.astype(nullable_dtype)).summary_frame()
    assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.thread_unsafe(reason="changes the global formula engine")
def test_handle_formula_data(engine, data, nullable_dtype):
    expected_data = numpy_data(data, nullable_dtype)
    (endog, exog), mask, _ = handle_formula_data(expected_data, None, "y ~ x1 + x2")
    result = handle_formula_data(data.astype(nullable_dtype), None, "y ~ x1 + x2")
    pd.testing.assert_frame_equal(result[0][0], endog)
    pd.testing.assert_frame_equal(result[0][1], exog)
    assert_array_equal(np.asarray(result[1]), np.asarray(mask))


@pytest.mark.thread_unsafe(reason="changes the global formula engine")
@pytest.mark.parametrize("dtype", ["boolean", "bool[pyarrow]"])
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("formula", ["y ~ b + x2", "y ~ 0 + b + x2"])
def test_boolean(engine, data, dtype, missing, formula):
    # The design matrix of NumPy bool data, which is categorical with patsy
    # and numeric with formulaic, without the rows with missing values
    if "pyarrow" in dtype:
        pytest.importorskip("pyarrow")
    data = data[["y", "x2"]].fillna(1.0)
    data["b"] = data["y"] > 4
    nullable = data.astype({"b": dtype})
    rows = [2, 9] if missing else []
    nullable.iloc[rows, 2] = pd.NA
    expected = smf.ols(formula, data.drop(data.index[rows])).fit()
    result = smf.ols(formula, nullable).fit()
    assert_allclose(result.params, expected.params, rtol=1e-12)
    assert list(result.params.index) == list(expected.params.index)
    assert result.nobs == expected.nobs
    predicted = result.predict(nullable)
    kept = predicted.drop(predicted.index[rows])
    assert_allclose(kept, expected.fittedvalues, rtol=1e-12)
    assert np.isnan(predicted.iloc[rows]).all()


@pytest.mark.thread_unsafe(reason="changes the global formula engine")
@pytest.mark.parametrize("dtype", ["string", "string[pyarrow]"])
@pytest.mark.parametrize("missing", [False, True])
def test_string(engine, data, dtype, missing):
    # The results of object strings, without the rows with missing values
    if "pyarrow" in dtype:
        pytest.importorskip("pyarrow")
    data = data[["y", "x2"]].fillna(1.0)
    labels = np.array(["a", "b", "c", "d"] * 10, dtype=object)
    data["s"] = pd.Series(labels, index=data.index, dtype=object)
    rows = [2, 9] if missing else []
    data.iloc[rows, 2] = np.nan
    nullable = data.astype({"s": dtype})
    expected = smf.ols("y ~ s + x2", data).fit()
    result = smf.ols("y ~ s + x2", nullable).fit()
    assert_allclose(result.params, expected.params, rtol=1e-12)
    assert list(result.params.index) == list(expected.params.index)
    assert result.nobs == expected.nobs == len(data) - len(rows)
    predicted = result.predict(nullable)
    kept = predicted.drop(predicted.index[rows])
    assert_allclose(kept, expected.fittedvalues, rtol=1e-12)
    assert np.isnan(predicted.iloc[rows]).all()


@pytest.mark.thread_unsafe(reason="changes the global formula engine")
def test_dict_data(engine, data, nullable_dtype):
    # The Series of a dict are converted like the columns of a DataFrame
    nullable = data[["y", "x1", "x2"]].astype(nullable_dtype)
    nullable["s"] = pd.Series(["a", "b"] * 20, index=data.index, dtype="string")
    nullable.iloc[[5], 3] = pd.NA
    formula = "y ~ x1 + x2 + s"
    expected = smf.ols(formula, nullable).fit()
    with pytest.warns(DeprecationWarning, match="dict data structures"):
        model = smf.ols(formula, {col: nullable[col] for col in nullable})
    result = model.fit()
    assert_allclose(result.params, expected.params, rtol=1e-12)
    assert list(result.params.index) == list(expected.params.index)
    assert result.nobs == expected.nobs
    assert list(result.model.data.row_labels) == list(expected.model.data.row_labels)
