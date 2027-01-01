from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager
import string
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
from packaging.version import Version, parse
import pandas as pd
from pandas import testing
from pandas.api.types import is_numeric_dtype
from pandas.tseries import offsets as frequencies
from pandas.tseries.frequencies import to_offset
from pandas.util._decorators import deprecate_kwarg as pd_deprecate_kwarg

from statsmodels._deprecated_names import VERSION_FLAG, deprecated_getattr
from statsmodels.tools.docstring_helpers import Substitution

if TYPE_CHECKING:
    from typing import TypeAlias


FuncType: TypeAlias = Callable[..., Any]
F = TypeVar("F", bound=FuncType)
__all__ = [
    "PD_LT_3",
    "PD_LT_3_1_0",
    "Substitution",
    "assert_frame_equal",
    "assert_index_equal",
    "assert_series_equal",
    "call_cached_func",
    "data_klasses",
    "deprecate_kwarg",
    "frequencies",
    "get_cached_doc",
    "get_cached_func",
    "is_float_index",
    "is_int_index",
    "is_numeric_dtype",
    "make_dataframe",
    "testing",
    "to_period_offset",
]

version = parse(pd.__version__)

PD_LT_3_1_0 = version < Version("3.0.99")
PD_LT_3 = version < Version("2.99.99")

data_klasses = (pd.Series, pd.DataFrame)

# Constants of statsmodels 0.15, deprecated, see __getattr__. The minimum
# version of pandas is newer than each of the flags
_PD_LT_2 = _PD_LT_2_1_0 = _PD_LT_2_2_0 = False
_MONTH_END = "ME"
_QUARTER_END = "QE"
_YEAR_END = "YE"
_FUTURE_STACK = {"future_stack": True}

assert_frame_equal = testing.assert_frame_equal
assert_index_equal = testing.assert_index_equal
assert_series_equal = testing.assert_series_equal


@contextmanager
def _infer_freq_returns_offset():
    """Context manager that requests offset return values from infer_freq"""
    # pandas 3.1 changes the return value of infer_freq
    try:
        with pd.option_context("future.infer_freq_returns_offset", True):
            yield
    except pd.errors.OptionError:
        # in older versions the option is not available and a str is returned
        yield


def infer_freq(index) -> str | None:
    """
    Infer the frequency string of a datetime index

    Parameters
    ----------
    index : DatetimeIndex or TimedeltaIndex
        The dates or time deltas to infer the frequency of.

    Returns
    -------
    str or None
        The inferred frequency string, or None if it cannot be inferred.
    """
    # pandas 3.1 changes the return value of infer_freq
    with _infer_freq_returns_offset():
        freq = pd.infer_freq(index)

    # new pandas versions returns BaseOffset
    if not isinstance(freq, str) and freq is not None:
        return freq.freqstr
    return freq


def is_int_index(index: pd.Index) -> bool:
    """
    Check if an index is integral

    Parameters
    ----------
    index : Index
        The index to check.

    Returns
    -------
    bool
        True if `index` is an Index with a NumPy integer dtype. False for
        other dtypes, including the nullable integer dtypes of pandas, and
        for a value that is not an Index.
    """
    return (
        isinstance(index, pd.Index)
        and isinstance(index.dtype, np.dtype)
        and np.issubdtype(index.dtype, np.integer)
    )


def is_float_index(index: pd.Index) -> bool:
    """
    Check if an index is floating

    Parameters
    ----------
    index : Index
        The index to check.

    Returns
    -------
    bool
        True if `index` is an Index with a NumPy floating dtype. False for
        other dtypes, including the nullable floating dtypes of pandas, and
        for a value that is not an Index.
    """
    return (
        isinstance(index, pd.Index)
        and isinstance(index.dtype, np.dtype)
        and np.issubdtype(index.dtype, np.floating)
    )


def rands_array(generator, nchars, size):
    """
    Generate an array of random strings

    Parameters
    ----------
    generator : numpy.random.Generator
        A NumPy random generator.
    nchars : int
        The number of characters in each string.
    size : int
        The number of strings.

    Returns
    -------
    ndarray
        An array of `size` random strings of letters and digits.
    """
    rands_chars = np.array(
        list(string.ascii_letters + string.digits), dtype=(np.str_, 1)
    )
    return generator.choice(rands_chars, size=nchars * size).view((np.str_, nchars))


def make_dataframe(generator=None):
    """
    Simple version of pandas._testing.makeDataFrame

    Parameters
    ----------
    generator : numpy.random.Generator, optional
        A NumPy random generator. If None, ``np.random.default_rng()`` is
        used.

    Returns
    -------
    DataFrame
        A DataFrame with 30 rows and 4 columns of standard normal data.
    """
    if generator is None:
        generator = np.random.default_rng()
    n = 30
    k = 4
    index = pd.Index(rands_array(generator=generator, nchars=10, size=n), name=None)
    data = {
        c: pd.Series(generator.standard_normal(n), index=index)
        for c in string.ascii_uppercase[:k]
    }

    return pd.DataFrame(data)


def _to_numpy(po):
    """
    The to_numpy of statsmodels 0.15, deprecated

    Parameters
    ----------
    po : DataFrame
        A pandas object.

    Returns
    -------
    ndarray
        The values of `po`.
    """
    try:
        return po.to_numpy()
    except AttributeError:
        return po.values


def get_cached_func(cached_prop):
    """
    Get the underlying function of a cached property

    Parameters
    ----------
    cached_prop : cache_readonly
        A cached property instance.

    Returns
    -------
    callable
        The wrapped function.
    """
    return cached_prop.fget


def call_cached_func(cached_prop, *args, **kwargs):
    """
    Call the underlying function of a cached property

    Parameters
    ----------
    cached_prop : cache_readonly
        A cached property instance.
    *args
        Positional arguments passed to the underlying function.
    **kwargs
        Keyword arguments passed to the underlying function.

    Returns
    -------
    object
        The result of calling the underlying function.
    """
    f = get_cached_func(cached_prop)
    return f(*args, **kwargs)


def get_cached_doc(cached_prop) -> str | None:
    """
    Get the docstring of the underlying function of a cached property

    Parameters
    ----------
    cached_prop : cache_readonly
        A cached property instance.

    Returns
    -------
    str or None
        The docstring of the underlying function.
    """
    return get_cached_func(cached_prop).__doc__


def to_period_offset(freq):
    """
    Convert the frequency of a PeriodIndex to a DateOffset

    Parameters
    ----------
    freq : str, datetime.timedelta, or DateOffset
        The frequency. A string is a period alias, such as "M" or "Q-DEC".

    Returns
    -------
    DateOffset
        The offset of the frequency.

    Notes
    -----
    pandas 2.2 deprecates period aliases such as "M" as offset aliases, and
    pandas 3 rejects them, unless ``is_period=True`` is passed to
    ``to_offset``.
    """
    return to_offset(freq, is_period=True)


def deprecate_kwarg(
    old_arg_name: str,
    new_arg_name: str | None,
    mapping: Mapping[Any, Any] | Callable[[Any], Any] | None = None,
    stacklevel: int = 2,
) -> Callable[[F], F]:
    """
    Decorator to deprecate a keyword argument of a function

    Parameters
    ----------
    old_arg_name : str
        Name of argument in function to deprecate.
    new_arg_name : str or None
        Name of preferred argument in function. Use None to raise warning
        that ``old_arg_name`` keyword is deprecated.
    mapping : dict or callable, optional
        If mapping is present, use it to translate old arguments to
        new arguments. A callable must do its own value checking;
        values not found in a dict will be raised as-is.
    stacklevel : int, optional
        How far up the stack the warning is to be logged.

    Returns
    -------
    callable
        A decorator that wraps the decorated function to warn on use of
        the deprecated keyword.
    """
    if PD_LT_3:
        return pd_deprecate_kwarg(
            old_arg_name=old_arg_name,
            new_arg_name=new_arg_name,
            mapping=mapping,
            stacklevel=stacklevel,
        )
    else:
        return pd_deprecate_kwarg(
            klass=FutureWarning,
            old_arg_name=old_arg_name,
            new_arg_name=new_arg_name,
            mapping=mapping,
            stacklevel=stacklevel,
        )


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "Appender": "statsmodels.tools.docstring_helpers:Appender",
        "cache_readonly": "pandas.util:cache_readonly",
        "FUTURE_STACK": (
            "statsmodels.compat.pandas:_FUTURE_STACK",
            'Use {"future_stack": True} instead.',
        ),
        "MONTH_END": (
            "statsmodels.compat.pandas:_MONTH_END",
            'Use the pandas alias "ME" instead.',
        ),
        "PD_LT_2": (
            "statsmodels.compat.pandas:_PD_LT_2",
            VERSION_FLAG,
        ),
        "PD_LT_2_1_0": (
            "statsmodels.compat.pandas:_PD_LT_2_1_0",
            VERSION_FLAG,
        ),
        "PD_LT_2_2_0": (
            "statsmodels.compat.pandas:_PD_LT_2_2_0",
            VERSION_FLAG,
        ),
        "QUARTER_END": (
            "statsmodels.compat.pandas:_QUARTER_END",
            'Use the pandas alias "QE" instead.',
        ),
        "YEAR_END": (
            "statsmodels.compat.pandas:_YEAR_END",
            'Use the pandas alias "YE" instead.',
        ),
        "to_numpy": (
            "statsmodels.compat.pandas:_to_numpy",
            "Use the to_numpy method of the pandas object instead.",
        ),
    },
)
