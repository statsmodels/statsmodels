from statsmodels.compat.pandas import (
    assert_frame_equal,
    cache_readonly as pandas_cache_readonly,
    call_cached_func,
    deprecate_kwarg,
    get_cached_doc,
    get_cached_func,
    is_float_index,
    is_int_index,
    make_dataframe,
)

import string
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.regression.linear_model import OLS, RegressionResults
from statsmodels.tools._decorators import cache_readonly


@pytest.mark.parametrize("int_type", ["u", "i"])
@pytest.mark.parametrize("int_size", [1, 2, 4, 8])
def test_is_int_index(int_type, int_size):
    index = pd.Index(np.arange(100), dtype=f"{int_type}{int_size}")
    assert is_int_index(index)
    assert not is_float_index(index)


@pytest.mark.parametrize("float_size", [4, 8])
def test_is_float_index(float_size):
    index = pd.Index(np.arange(100.0), dtype=f"f{float_size}")
    assert is_float_index(index)
    assert not is_int_index(index)


def test_make_dataframe():
    # The labels of the index are drawn first, 10 characters each, then 30
    # standard normal values for each of the columns A, B, C and D
    df = make_dataframe(np.random.default_rng(1234))
    rng = np.random.default_rng(1234)
    chars = rng.choice(list(string.ascii_letters + string.digits), size=300)
    labels = ["".join(chars[10 * i : 10 * (i + 1)]) for i in range(30)]
    values = {col: rng.standard_normal(30) for col in "ABCD"}
    expected = pd.DataFrame(values, index=pd.Index(np.array(labels, dtype=object)))
    assert_frame_equal(df, expected)


def test_make_dataframe_default_generator():
    df = make_dataframe()
    assert df.shape == (30, 4)
    assert list(df.columns) == ["A", "B", "C", "D"]
    assert (df.dtypes == np.float64).all()
    allowed = set(string.ascii_letters + string.digits)
    assert all(len(label) == 10 and set(label) <= allowed for label in df.index)


@pytest.mark.parametrize(
    "decorator",
    [cache_readonly, pandas_cache_readonly],
    ids=["statsmodels", "pandas"],
)
def test_cached_func(decorator):
    def value(self):
        """The number of calls"""
        self.calls += 1
        return self.calls

    class Cached:
        def __init__(self):
            self.calls = 0

        cached_value = decorator(value)

    obj = Cached()
    assert obj.cached_value == 1
    assert obj.cached_value == 1
    assert get_cached_func(Cached.cached_value) is value
    assert get_cached_doc(Cached.cached_value) == "The number of calls"
    # The underlying function is called again, the cached value is unchanged
    assert call_cached_func(Cached.cached_value, obj) == 2
    assert obj.cached_value == 1


def test_call_cached_func_bypasses_cache():
    rng = np.random.default_rng(0)
    exog = np.column_stack([np.ones(50), rng.standard_normal((50, 2))])
    endog = exog @ [1.0, 0.5, -0.25] + rng.standard_normal(50)
    res = OLS(endog, exog).fit()
    sentinel = object()
    res._cache["aic"] = sentinel
    # Gaussian log-likelihood at the least squares estimate
    nobs = 50
    ssr = np.linalg.lstsq(exog, endog, rcond=None)[1][0]
    llf = -nobs / 2 * (np.log(2 * np.pi) + np.log(ssr / nobs) + 1)
    expected = -2 * llf + 2 * 3
    aic = call_cached_func(RegressionResults.aic, res)
    assert_allclose(aic, expected, rtol=1e-12)
    assert res.aic is sentinel


# Tests for vendored deprecate_kwarg. Adapted directly from:
#     pandas/tests/util/test_deprecate_kwarg.py
# (relocated from test_docstring_helpers.py, which does not test this
# module: deprecate_kwarg lives in statsmodels.compat.pandas, not
# statsmodels.tools.docstring_helpers)


@deprecate_kwarg(old_arg_name="old", new_arg_name="new")
def _f1(new=False):
    return new


_f2_mappings = {"yes": True, "no": False}


@deprecate_kwarg(old_arg_name="old", new_arg_name="new", mapping=_f2_mappings)
def _f2(new=False):
    return new


def _f3_mapping(x):
    return x + 1


@deprecate_kwarg(old_arg_name="old", new_arg_name="new", mapping=_f3_mapping)
def _f3(new=0):
    return new


@deprecate_kwarg(old_arg_name="old", new_arg_name=None)
def _f4(old=True, unchanged=True):
    return old, unchanged


@pytest.mark.parametrize("key,warns", [("old", True), ("new", False)])
def test_deprecate_kwarg(key, warns):
    x = 78
    if warns:
        with pytest.warns(FutureWarning):
            assert _f1(**{key: x}) == x
    else:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            assert _f1(**{key: x}) == x
        assert len(w) == 0


@pytest.mark.parametrize("key", list(_f2_mappings.keys()))
def test_dict_deprecate_kwarg(key):
    with pytest.warns(FutureWarning):
        assert _f2(old=key) == _f2_mappings[key]


@pytest.mark.parametrize("key", ["bogus", 12345, -1.23])
def test_missing_deprecate_kwarg(key):
    # keys not in mapping are forwarded unchanged
    with pytest.warns(FutureWarning):
        assert _f2(old=key) == key


@pytest.mark.parametrize("x", [1, -1.4, 0])
def test_callable_deprecate_kwarg(x):
    with pytest.warns(FutureWarning):
        assert _f3(old=x) == _f3_mapping(x)


def test_bad_deprecate_kwarg():
    msg = "mapping from old to new argument values must be dict or callable!"
    with pytest.raises(TypeError, match=msg):

        @deprecate_kwarg("old", "new", mapping=0)
        def f4(new=None):
            return new


@pytest.mark.parametrize("key", ["old", "unchanged"])
def test_deprecate_keyword(key):
    x = 9
    if key == "old":
        expected = (x, True)
        with pytest.warns(FutureWarning):
            assert _f4(**{key: x}) == expected
    else:
        expected = (True, x)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            assert _f4(**{key: x}) == expected
        assert len(w) == 0
