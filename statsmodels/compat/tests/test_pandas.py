from statsmodels.compat.pandas import (
    FUTURE_STACK,
    MONTH_END,
    PD_LT_3,
    PD_LT_3_1_0,
    QUARTER_END,
    YEAR_END,
    _infer_freq_returns_offset,
    assert_frame_equal,
    assert_series_equal,
    cache_readonly as pandas_cache_readonly,
    call_cached_func,
    deprecate_kwarg,
    get_cached_doc,
    get_cached_func,
    infer_freq,
    is_float_index,
    is_int_index,
    make_dataframe,
    to_numpy,
    to_period_offset,
)

import string
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
from pandas.tseries.frequencies import to_offset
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


@pytest.mark.parametrize(
    "value, is_int, is_float",
    [
        (pd.RangeIndex(5), True, False),
        (pd.Index([1, 2], dtype="Int64"), False, False),
        (pd.Index([1.0, 2.0], dtype="Float64"), False, False),
        (pd.Index(["a", "b"]), False, False),
        (pd.Series(np.arange(3)), False, False),
        (np.arange(3.0), False, False),
    ],
    ids=["range", "nullable-int", "nullable-float", "str", "series", "ndarray"],
)
def test_is_int_float_index_other(value, is_int, is_float):
    # Only an Index with a NumPy integer or floating dtype qualifies
    assert is_int_index(value) is is_int
    assert is_float_index(value) is is_float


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


def test_version_flags():
    major, minor = (int(part) for part in pd.__version__.split(".")[:2])
    assert PD_LT_3 is (major < 3)
    assert PD_LT_3_1_0 is ((major, minor) < (3, 1))


def test_offset_alias_constants():
    assert to_offset(MONTH_END) == pd.offsets.MonthEnd()
    assert to_offset(QUARTER_END) == pd.offsets.QuarterEnd(startingMonth=12)
    assert to_offset(YEAR_END) == pd.offsets.YearEnd(month=12)


def test_future_stack():
    df = pd.DataFrame(
        [[1.0, np.nan], [3.0, 4.0]], index=["r0", "r1"], columns=["a", "b"]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stacked = df.stack(**FUTURE_STACK)
    # The new implementation of stack keeps missing values
    index = pd.MultiIndex.from_product([["r0", "r1"], ["a", "b"]])
    expected = pd.Series([1.0, np.nan, 3.0, 4.0], index=index)
    assert_series_equal(stacked, expected)


def _has_infer_freq_option():
    try:
        pd.get_option("future.infer_freq_returns_offset")
    except pd.errors.OptionError:
        return False
    return True


HAS_INFER_FREQ_OPTION = _has_infer_freq_option()


@pytest.mark.skipif(
    not HAS_INFER_FREQ_OPTION, reason="pandas without the option (< 3.1)"
)
def test_infer_freq_returns_offset_option():
    index = pd.date_range("2000-01-31", periods=6, freq=MONTH_END)
    before = pd.get_option("future.infer_freq_returns_offset")
    with _infer_freq_returns_offset():
        assert pd.get_option("future.infer_freq_returns_offset") is True
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            freq = pd.infer_freq(index)
    assert freq == pd.offsets.MonthEnd()
    assert pd.get_option("future.infer_freq_returns_offset") == before


@pytest.mark.skipif(HAS_INFER_FREQ_OPTION, reason="pandas with the option (3.1+)")
def test_infer_freq_returns_offset_no_option():
    # Without the option, infer_freq returns a str, without a warning
    index = pd.date_range("2000-01-31", periods=6, freq=MONTH_END)
    with _infer_freq_returns_offset():
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            freq = pd.infer_freq(index)
    assert freq == MONTH_END


@pytest.mark.parametrize(
    "freq", ["D", "h", "min", "B", "W-WED", "2D", "MS", "ME", "QE", "YE"]
)
def test_infer_freq(freq):
    # The str form of the frequency of the index the dates were generated with
    index = pd.date_range("2000-01-03", periods=12, freq=freq)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        inferred = infer_freq(index)
        inferred_without_freq = infer_freq(pd.DatetimeIndex(index.values))
    assert isinstance(inferred, str)
    assert inferred == index.freqstr
    assert inferred_without_freq == index.freqstr


def test_infer_freq_timedelta_index():
    index = pd.TimedeltaIndex(np.arange(6, 36, 6).astype("m8[h]"))
    assert infer_freq(index) == "6h"


def test_infer_freq_irregular():
    index = pd.DatetimeIndex(["2000-01-01", "2000-01-02", "2000-01-04", "2000-01-08"])
    assert infer_freq(index) is None


@pytest.mark.parametrize(
    "value",
    [
        pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}),
        pd.Series([1.0, 2.0, 3.0]),
        pd.TimedeltaIndex(np.array([1, 3], dtype="m8[h]")),
    ],
    ids=["dataframe", "series", "timedelta-index"],
)
def test_to_numpy(value):
    arr = to_numpy(value)
    assert type(arr) is np.ndarray
    np.testing.assert_array_equal(arr, np.asarray(value))
    assert arr.dtype == np.asarray(value).dtype


@pytest.mark.parametrize(
    "freq, expected",
    [
        ("M", pd.offsets.MonthEnd()),
        ("2M", pd.offsets.MonthEnd(2)),
        ("Q-DEC", pd.offsets.QuarterEnd(startingMonth=12)),
        ("Q-MAR", pd.offsets.QuarterEnd(startingMonth=3)),
        ("Y", pd.offsets.YearEnd(month=12)),
        ("W-SUN", pd.offsets.Week(weekday=6)),
        ("D", pd.offsets.Day()),
        ("h", pd.offsets.Hour()),
        (pd.offsets.MonthEnd(2), pd.offsets.MonthEnd(2)),
    ],
    ids=["M", "2M", "Q-DEC", "Q-MAR", "Y", "W-SUN", "D", "h", "MonthEnd"],
)
def test_to_period_offset(freq, expected):
    offset = to_period_offset(freq)
    assert offset == expected
    if isinstance(freq, str):
        # The freq of periods with the alias
        assert offset == pd.period_range("2000-01-01", periods=2, freq=freq).freq


@pytest.mark.parametrize("freq", [MONTH_END, QUARTER_END, YEAR_END])
def test_to_period_offset_offset_alias(freq):
    # Offset aliases are not period aliases; tsa_model falls back to
    # to_offset when this raises
    with pytest.raises(ValueError, match=freq):
        to_period_offset(freq)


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
