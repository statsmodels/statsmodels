import ast
import copy
import json
from pathlib import Path
import pickle
import re
import types
import warnings

import numpy as np
from numpy.testing import assert_equal
import pandas as pd
import pytest

from statsmodels import option_context
from statsmodels.tools import _decorators
from statsmodels.tools._decorators import (
    ResettableCache,
    cache_readonly,
    cache_writable,
    deprecated_alias,
)
from statsmodels.tools.sm_exceptions import CacheWriteWarning


def test_resettable_cache():
    # The items are also the attributes
    cache = ResettableCache({"a": 1}, b=2)
    assert cache.a == 1
    assert cache.b == 2
    cache.c = 3
    cache["d"] = 4
    assert cache.d == 4
    assert cache == {"a": 1, "b": 2, "c": 3, "d": 4}


def test_cache_readonly():

    class Example:
        def __init__(self):
            self._cache = {}
            self.a = 0

        @cache_readonly
        def b(self):
            return 1

    ex = Example()

    # Try accessing/setting a readonly attribute
    assert_equal(ex.__dict__, dict(a=0, _cache={}))

    b = ex.b
    assert_equal(b, 1)
    assert_equal(
        ex.__dict__,
        dict(
            a=0,
            _cache=dict(
                b=1,
            ),
        ),
    )
    # assert_equal(ex.__dict__, dict(a=0, b=1, _cache=dict(b=1)))

    with pytest.raises(AttributeError):
        ex.b = -1

    assert_equal(
        ex._cache,
        dict(
            b=1,
        ),
    )


def test_cache_readonly_class_access():
    calls = []

    class Example:
        @cache_readonly
        def b(self):
            """The b value."""
            calls.append(None)
            return 1

    # On the class, the descriptor is returned, with the docstring and name of
    # the method, so that the documentation tools find them
    assert Example.b is Example.__dict__["b"]
    assert Example.b.__doc__ == "The b value."
    assert Example.b.__name__ == "b"

    # An instance without a cache gets one on the first access
    ex = Example()
    assert not hasattr(ex, "_cache")
    assert ex.b == 1
    assert ex.b == 1
    assert ex._cache == {"b": 1}
    assert len(calls) == 1


@pytest.mark.parametrize("cachename", [None, "_other_cache"])
def test_cache_readonly_base_class(cachename):
    # _cache_readonly()(func) returns a CachedAttribute. Its subclass
    # cache_writable overrides __call__, so the base class is used directly
    calls = []

    class Example:
        @_decorators._cache_readonly(cachename=cachename)
        def c(self):
            """The c value."""
            calls.append(None)
            return 2

    store = "_cache" if cachename is None else cachename
    descriptor = vars(Example)["c"]
    assert type(descriptor) is _decorators.CachedAttribute
    assert descriptor.cachename == store
    # The value is computed once and cached under the cache name
    ex = Example()
    assert ex.c == 2
    assert ex.c == 2
    assert vars(ex) == {store: {"c": 2}}
    assert len(calls) == 1
    # On the class, the undecorated method is returned
    assert Example.c.__doc__ == "The c value."


@pytest.mark.parametrize("accessed", [True, False], ids=["cached", "not-cached"])
def test_cached_attribute_set_warns(accessed):
    # Assigning to a CachedAttribute warns and changes nothing. Its subclass
    # CachedWritableAttribute overrides __set__, so the base class is used
    # directly
    class Example:
        @_decorators.CachedAttribute
        def c(self):
            return 2

    ex = Example()
    if accessed:
        assert ex.c == 2
    before = vars(ex).copy()
    match = r"^The attribute 'c' cannot be overwritten$"
    with pytest.warns(CacheWriteWarning, match=match) as w:
        ex.c = 5
    assert len(w) == 1
    # The warning points at the assignment
    assert Path(w[0].filename).name == Path(__file__).name
    # Neither the instance nor its cache holds the assigned value
    assert vars(ex) == before
    assert ex.c == 2
    assert vars(ex) == {"_cache": {"c": 2}}


@pytest.mark.parametrize("cachename", [None, "_other_cache"])
def test_cache_writable(cachename):
    calls = []

    class Example:
        @cache_writable(cachename=cachename)
        def c(self):
            """The c value."""
            calls.append(None)
            return 2

    store = "_cache" if cachename is None else cachename
    ex = Example()
    assert not hasattr(ex, store)
    # The cache is created on the first access and the value is computed once
    assert ex.c == 2
    assert ex.c == 2
    assert getattr(ex, store) == {"c": 2}
    assert len(calls) == 1
    # Unlike cache_readonly, the cached value can be replaced
    ex.c = 5
    assert ex.c == 5
    assert getattr(ex, store) == {"c": 5}
    assert len(calls) == 1

    # On the class, the undecorated method is returned
    method = Example.c
    assert method.__doc__ == "The c value."
    assert method(ex) == 2
    assert len(calls) == 2


@pytest.mark.parametrize("cachename", [None, "_other_cache"])
@pytest.mark.parametrize("cache", ["missing", None], ids=["no-cache", "cache-none"])
def test_cache_writable_set_before_get(cachename, cache):
    # Setting the value before the first access creates the cache, as the
    # first access does
    class Example:
        @cache_writable(cachename=cachename)
        def c(self):
            return 2

    store = "_cache" if cachename is None else cachename
    ex = Example()
    if cache is None:
        setattr(ex, store, None)
    ex.c = 5
    assert getattr(ex, store) == {"c": 5}
    assert ex.c == 5


def dummy_factory(msg, remove_version, warning):
    class Dummy:
        y = deprecated_alias(
            "y", "x", remove_version=remove_version, msg=msg, warning=warning
        )

        def __init__(self, y):
            self.x = y

    return Dummy(1)


@pytest.mark.parametrize("warning", [FutureWarning, UserWarning])
@pytest.mark.parametrize("remove_version", [None, "0.11"])
@pytest.mark.parametrize("msg", ["test message", None])
def test_deprecated_alias(msg, remove_version, warning):
    if msg is not None:
        expected = msg
    elif remove_version is not None:
        expected = "y is a deprecated alias for x, will be removed in version 0.11"
    else:
        expected = "y is a deprecated alias for x"
    match = f"^{re.escape(expected)}$"

    dummy_set = dummy_factory(msg, remove_version, warning)
    with pytest.warns(warning, match=match) as w:
        dummy_set.y = 2
    assert dummy_set.x == 2
    assert len(w) == 1
    assert w[0].category is warning
    # The warning points at the line that used the alias
    assert Path(w[0].filename).name == Path(__file__).name

    dummy_get = dummy_factory(msg, remove_version, warning)
    with pytest.warns(warning, match=match) as w:
        x = dummy_get.y
    assert x == 1
    assert len(w) == 1
    assert w[0].category is warning
    assert Path(w[0].filename).name == Path(__file__).name


@pytest.mark.parametrize("value", [None, 0, "b"], ids=["none", "zero", "str"])
def test_cache_readonly_computed_once(value):
    # Every result, None and falsy ones included, is computed once and then
    # read from the cache
    calls = []

    class Example:
        @cache_readonly
        def b(self):
            calls.append(None)
            return value

    ex = Example()
    assert ex.b is value
    assert ex.b is value
    assert ex._cache == {"b": value}
    assert len(calls) == 1


def test_cache_readonly_deleted_value_computed_again():
    # remove_data deletes the cached values, so that they are computed again
    # from what is left on the next access
    calls = []

    class Example:
        def __init__(self):
            self.x = None

        @cache_readonly
        def b(self):
            calls.append(None)
            return self.x

    ex = Example()
    assert ex.b is None
    ex.x = 2
    # The cached None is kept until it is deleted
    assert ex.b is None
    assert len(calls) == 1
    del ex._cache["b"]
    assert ex.b == 2
    assert ex._cache == {"b": 2}
    assert len(calls) == 2


def test_stub_declares_public_names():
    # The stub replaces the module for the type checkers, which report a name
    # that it does not declare as missing from the module
    stub = Path(_decorators.__file__).with_suffix(".pyi")
    if not stub.exists():
        pytest.skip("The stub is not installed")
    declared = set()
    for node in ast.parse(stub.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            declared.add(node.name)
        elif isinstance(node, ast.Assign):
            declared.update(t.id for t in node.targets if isinstance(t, ast.Name))
    assert set(_decorators.__all__) <= declared


def test_cached_data():
    # cached_data caches like cache_readonly. remove_data tells the two apart,
    # so a cache_readonly attribute is not a cached_data one
    calls = []

    class Example:
        @_decorators.cached_data
        def a(self):
            calls.append(None)
            return [1, 2]

        @cache_readonly
        def b(self):
            return 1

    ex = Example()
    assert ex.a is ex.a
    assert ex._cache == {"a": [1, 2]}
    assert len(calls) == 1
    assert isinstance(vars(Example)["a"], cache_readonly)
    assert not isinstance(vars(Example)["b"], _decorators.cached_data)
    assert vars(Example)["a"].__name__ == "a"


@pytest.mark.parametrize("decorator", [cache_readonly, cache_writable()])
@pytest.mark.parametrize(
    "value, expected",
    [
        (np.float64(1.5), 1.5),
        (np.float32(2.5), 2.5),
        (np.int64(3), 3),
        (np.bool_(True), True),
        (np.array(3.5), 3.5),
        (np.array(4), 4),
    ],
)
def test_cache_python_scalar(decorator, value, expected):
    class Example:
        @decorator
        def stat(self):
            return value

    ex = Example()
    # the computed value and the cached value
    for result in (ex.stat, ex.stat, ex._cache["stat"]):
        if isinstance(expected, float):
            assert type(result) is _decorators._FloatScalar
        else:
            assert type(result) is type(expected)
        assert not isinstance(result, np.generic)
        assert result == expected


def test_float_scalar_is_a_float():
    value = _decorators._python_scalar(np.float64(0.12345))
    assert isinstance(value, float)
    assert repr(value) == "0.12345"
    assert str(value) == "0.12345"
    assert f"{value:.2f}" == "0.12"
    assert json.dumps(value) == "0.12345"
    assert hash(value) == hash(0.12345)
    # arithmetic, rounding, pickling and copying return a float
    for result in (
        value + 1,
        value * 2,
        -value,
        round(value, 2),
        pickle.loads(pickle.dumps(value)),
        copy.deepcopy(value),
    ):
        assert type(result) is float
    assert pickle.loads(pickle.dumps(value)) == 0.12345
    with pytest.raises(AttributeError, match="'float' object has no attribute"):
        value.not_an_attribute  # noqa: B018


def test_float_scalar_in_numpy_and_pandas_functions():
    # NumPy functions look for methods of their argument. No warning.
    value = _decorators._python_scalar(np.float64(0.12345))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.round(value, 3) == 0.123
        assert np.ndim(value) == 0
        assert np.shape(value) == ()
        assert np.asarray(value).dtype == np.float64
        assert np.add(value, 1) == 1.12345
        assert np.isfinite(value)
        series = pd.Series([value, 1.0])
        assert series.dtype == np.float64
        frame = pd.DataFrame({"a": value}, index=[0, 1])
        assert frame["a"].dtype == np.float64


@pytest.mark.parametrize(
    "use, expected",
    [
        (lambda value: value.round(3), np.float64(0.123)),
        (lambda value: value.item(), 0.12345),
        (lambda value: value.dtype, np.dtype(np.float64)),
        (lambda value: value.shape, ()),
        (lambda value: value.ndim, 0),
        (lambda value: value.astype(np.float32), np.float32(0.12345)),
        (lambda value: value.tolist(), 0.12345),
    ],
    ids=["round", "item", "dtype", "shape", "ndim", "astype", "tolist"],
)
def test_float_scalar_numpy_attributes_are_deprecated(use, expected):
    # Results were NumPy scalars before 0.16. Their attributes still work.
    value = _decorators._python_scalar(np.array(0.12345))
    match = "Scalar results are Python floats since statsmodels 0.16"
    with pytest.warns(FutureWarning, match=match):
        result = use(value)
    assert result == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize(
    "divide, expected",
    [
        (lambda one, zero: one / 0, np.inf),
        (lambda one, zero: one / np.float64(0), np.inf),
        (lambda one, zero: -one / zero, -np.inf),
        (lambda one, zero: one / zero, np.inf),
        (lambda one, zero: 1 / zero, np.inf),
        (lambda one, zero: -2.5 / zero, -np.inf),
        (lambda one, zero: zero / zero, np.nan),
    ],
    ids=["int", "numpy", "negative", "result", "by result", "-2.5", "nan"],
)
def test_float_scalar_division_by_zero_is_deprecated(divide, expected):
    # Results were NumPy scalars before 0.16, which give inf or nan
    one, zero = (_decorators._python_scalar(np.float64(x)) for x in (1, 0))
    with pytest.warns(FutureWarning, match="raise a ZeroDivisionError") as record:
        with np.errstate(divide="ignore", invalid="ignore"):
            result = divide(one, zero)
    assert_equal(result, expected)
    assert type(result) is float
    assert record[0].filename == __file__


def test_python_scalars_option_division_by_zero():
    with option_context("future.python_scalars", True):
        zero = _decorators._python_scalar(np.float64(0))
        for divide in (lambda: 1 / zero, lambda: zero / 0):
            with pytest.raises(ZeroDivisionError):
                divide()


def test_float_scalar_division():
    value = _decorators._python_scalar(np.float64(0.5))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for result, expected in ((value / 4, 0.125), (4 / value, 8.0), (0 / value, 0.0)):
            assert type(result) is float
            assert result == expected
        assert_equal(value / np.array([1.0, 2.0]), [0.5, 0.25])
        assert_equal(np.array([1.0, 2.0]) / value, [2.0, 4.0])


@pytest.mark.parametrize("decorator", [cache_readonly, cache_writable()])
@pytest.mark.parametrize(
    "value",
    [
        np.array([1.5]),
        np.array([[2.5]]),
        np.datetime64("2000-01-01"),
        np.str_("a"),
        np.complex128(1 + 1j),
        np.array("b"),
        "c",
    ],
)
def test_cache_other_values_unchanged(decorator, value):
    class Example:
        @decorator
        def stat(self):
            return value

    assert Example().stat is value


def test_python_float_gets_the_numpy_attributes():
    # a result that is computed from other scalar results is a float
    rsquared = _decorators._python_scalar(np.float64(0.25))
    value = _decorators._python_scalar(1 - rsquared)
    assert type(1 - rsquared) is float
    assert type(value) is _decorators._FloatScalar
    with pytest.warns(FutureWarning, match="future.python_scalars") as record:
        assert value.item() == 0.75
    assert record[0].filename == __file__


def test_python_scalars_option():
    with option_context("future.python_scalars", True):
        for value in (np.float64(0.25), np.array(0.25), np.float32(0.25), 0.25):
            result = _decorators._python_scalar(value)
            assert type(result) is float
            assert result == 0.25
        assert _decorators._python_scalar(np.int64(2)) == 2
    assert type(_decorators._python_scalar(0.25)) is _decorators._FloatScalar


def test_float_scalar_silent_inside_statsmodels():
    # the code of statsmodels can use the attributes without a warning
    value = _decorators._python_scalar(np.float64(0.12345))

    def use(value):
        return value.round(3)

    def in_module(name):
        # the same function as a function of another module
        return types.FunctionType(use.__code__, {"__name__": name})

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert in_module("statsmodels.stats.example")(value) == 0.123
    test_module = in_module("statsmodels.stats.tests.test_example")
    with pytest.warns(FutureWarning, match="Scalar results are Python floats"):
        assert test_module(value) == 0.123
