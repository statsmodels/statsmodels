"""Validation helpers for array-like and scalar inputs"""

from __future__ import annotations

from collections.abc import Mapping
import math
import numbers
import operator
from typing import TYPE_CHECKING, Any, Literal, overload
import warnings

import numpy as np
import pandas as pd

from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

if TYPE_CHECKING:
    from collections.abc import Sequence


def _right_squeeze(arr, stop_dim=0):
    """
    Remove trailing singleton dimensions

    Parameters
    ----------
    arr : ndarray
        Input array
    stop_dim : int
        Dimension where checking should stop so that shape[i] is not checked
        for i < stop_dim

    Returns
    -------
    squeezed : ndarray
        Array with all trailing singleton dimensions (0 or 1) removed.
        Singleton dimensions for dimension < stop_dim are retained.

    """
    last = arr.ndim
    for s in reversed(arr.shape):
        if s > 1:
            break
        last -= 1
    last = max(last, stop_dim)

    return arr.reshape(arr.shape[:last])


def _floating_dtype(obj):
    """
    The floating dtype that array_like uses for ``dtype=np.floating``

    Single, double and extended precision, real or complex, keep their dtype.
    Everything else, including integer, boolean and half precision input,
    becomes double.
    """
    dtype = getattr(obj, "dtype", None)
    if not isinstance(dtype, np.dtype):
        # lists, DataFrames and pandas extension arrays
        dtype = np.asarray(obj).dtype
    if dtype.kind == "f" and dtype.itemsize >= 4:
        return dtype
    if dtype.kind == "c":
        # complex input, for example from complex step differentiation
        return dtype
    return np.dtype(np.double)


def _check_complex(obj, name):
    """
    Use complex data with zero imaginary part as real data, warn for others

    No statistic in statsmodels is defined for complex data. Complex data whose
    imaginary parts are all 0 are real data stored as complex, so they are
    converted to the real dtype of the same precision, float32 for complex64
    and float64 for complex128. pandas objects keep their type and index, and
    only the complex columns of a DataFrame are converted. Other complex data
    give complex or wrong results, or a results method raises, so they are
    deprecated where they enter and are returned unchanged. Arrays, pandas
    objects and sequences are checked. A ragged sequence, which is not an
    array, is returned unchanged for the caller's own check.

    Parameters
    ----------
    obj : object
        The data to check.
    name : str
        The name of the data, used in the warning.

    Returns
    -------
    object
        A copy of `obj` with real values if it is complex with zero imaginary
        part, as an ndarray unless it is a pandas object or a scalar, and
        otherwise `obj` itself. A Python complex becomes a float and a NumPy
        complex scalar a NumPy real scalar.
    """
    if isinstance(obj, pd.DataFrame):
        # by column, since a frame with other columns is an object array
        is_complex = any(dtype.kind == "c" for dtype in obj.dtypes)
    else:
        try:
            is_complex = np.iscomplexobj(obj)
        except ValueError:
            return obj
    if not is_complex:
        return obj
    if isinstance(obj, pd.DataFrame):
        columns = [i for i, dtype in enumerate(obj.dtypes) if dtype.kind == "c"]
        values = [obj.iloc[:, i].to_numpy() for i in columns]
        if all(np.all(v.imag == 0) for v in values):
            obj = obj.copy()
            for i, v in zip(columns, values, strict=True):
                # by position, which also works with duplicate column labels
                obj.isetitem(i, v.real.copy())
            return obj
    elif isinstance(obj, pd.Series):
        values = obj.to_numpy()
        if np.all(values.imag == 0):
            return pd.Series(values.real.copy(), index=obj.index, name=obj.name)
    else:
        arr = np.asarray(obj)
        if np.all(arr.imag == 0):
            if arr.ndim == 0 and not isinstance(obj, np.ndarray):
                # a scalar, such as a count or a sample size, stays a scalar
                real = arr.real[()]
                return real if isinstance(obj, np.generic) else real.item()
            # a copy, so that the result does not share memory with obj
            return arr.real.copy()
    warnings.warn(
        f"{name} is complex with a nonzero imaginary part. Statistics are not "
        "defined for complex data, and their results can be complex or wrong. "
        "Complex data with a nonzero imaginary part are deprecated and will "
        "raise a TypeError after statsmodels 0.18 is released.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    return obj


def _to_float(arr):
    """
    Convert integer, boolean and nullable data to float64

    Models compute in floating point. Products of integer data, such as the
    sum of squares of an int8 endog, overflow silently in the integer dtype.
    Arrays, NumPy scalars and pandas objects with an integer or boolean dtype
    or a pandas nullable dtype (``Int64``, ``Float64``, ``boolean``, pyarrow
    dtypes) are converted and keep their type, with ``pd.NA`` as nan. Such
    columns of a DataFrame are converted and its other columns are kept.
    NumPy floating point data, other dtypes and values without a dtype, such
    as Python scalars, are returned unchanged.

    Use it where the type of the input must be kept, for example a pandas
    object whose index is used later or a scalar that is returned as a
    scalar. Use ``array_like(x, "x", dtype=np.floating)`` instead where the
    input is converted to an ndarray anyway.
    """
    if isinstance(arr, pd.DataFrame):
        columns = [
            i
            for i, dtype in enumerate(arr.dtypes)
            if dtype.kind in ("b", "i", "u")
            # a nullable float column has kind "f" but is not a numpy dtype
            or (dtype.kind == "f" and not isinstance(dtype, np.dtype))
        ]
        if columns:
            # by position, which also works with duplicate column labels
            arr = arr.copy()
            for i in columns:
                if isinstance(arr.dtypes.iloc[i], np.dtype):
                    arr.isetitem(i, arr.iloc[:, i].astype(np.double))
                else:
                    # a nullable column, integer, boolean or float: to_numpy turns NA into nan
                    arr.isetitem(
                        i,
                        arr.iloc[:, i].to_numpy(dtype=np.double, na_value=np.nan),
                    )
        return arr
    kind = getattr(getattr(arr, "dtype", None), "kind", None)
    if kind in ("b", "i", "u"):
        return arr.astype(np.double)
    if kind == "f" and not isinstance(arr.dtype, np.dtype):
        # a nullable float Series keeps its type, with NA as nan
        return arr.astype(np.double)
    return arr


def _nullable_to_numpy(arr):
    """
    Convert nullable pandas data to NumPy dtypes, keeping integer data integer

    Without missing values, the nullable columns get the NumPy dtype of their
    values, for example int64 for Int64 and bool for boolean, as ``np.asarray``
    gives them. Data with missing values (``pd.NA``) are converted by
    ``_to_float``, so that NA becomes nan in double columns.
    """
    if arr.isna().to_numpy().any():
        return _to_float(arr)
    if isinstance(arr, pd.Series):
        return arr.astype(getattr(arr.dtype, "numpy_dtype", arr.dtype))
    arr = arr.copy()
    for i, dtype in enumerate(arr.dtypes):
        if not isinstance(dtype, np.dtype) and hasattr(dtype, "numpy_dtype"):
            arr.isetitem(i, arr.iloc[:, i].astype(dtype.numpy_dtype))
    return arr


def _is_real_numpy_dtype(dtype):
    """
    True for a NumPy boolean, integer or floating dtype, not a pandas dtype
    """
    return isinstance(dtype, np.dtype) and dtype.kind in "biuf"


def _require_array(obj, name, dtype, order, contiguous, writeable, allow_complex):
    """
    The conversion of array_like, whose parameters it takes

    The dimensions are checked by the caller.
    """
    # Boolean, integer and floating pandas data are converted once, here. Their
    # dtypes are slow to read, and the steps below would read them several times
    if isinstance(obj, pd.Series):
        if _is_real_numpy_dtype(obj.dtype):
            obj = obj.to_numpy()
    elif isinstance(obj, pd.DataFrame):
        if all(map(_is_real_numpy_dtype, obj.dtypes)):
            obj = obj.to_numpy()
    real_dtype = (
        dtype is not None
        and dtype is not np.floating
        and np.dtype(dtype).kind in "biuf"
    )
    if real_dtype or not allow_complex:
        obj = _check_complex(obj, name)
    if dtype is np.floating:
        dtype = _floating_dtype(obj)
    if isinstance(obj, (pd.DataFrame, pd.Series)) and not all(
        isinstance(dtype, np.dtype)
        for dtype in (obj.dtypes if isinstance(obj, pd.DataFrame) else [obj.dtype])
    ):
        # a pandas object with a nullable dtype, which np.require cannot read
        # as is, converts to plain dtypes first; with dtype=None, data without
        # missing values keep their dtype, so that integer labels stay integer
        obj = _nullable_to_numpy(obj) if dtype is None else _to_float(obj)
    # "E" makes np.require return a base-class ndarray, as np.asarray does
    reqs = ["E", "W"] if writeable else ["E"]
    if order == "C" or contiguous:
        reqs += ["C"]
    elif order == "F":
        reqs += ["F"]
    return np.require(obj, dtype=dtype, requirements=reqs)


def array_like(
    obj,
    name,
    *,
    dtype=np.double,
    ndim=None,
    maxdim=None,
    mindim: int = 1,
    shape=None,
    order=None,
    contiguous=False,
    optional=False,
    writeable=True,
    allow_complex=True,
):
    """
    Convert array-like to a ndarray and check conditions

    Parameters
    ----------
    obj : array_like
         An array, any object exposing the array interface, an object whose
        __array__ method returns an array, or any (nested) sequence.
    name : str
        Name of the variable to use in exceptions
    dtype : numpy.dtype, str or numpy.floating, optional
        Required dtype. Default is double. If None, does not change the dtype
        of obj (if present) or uses NumPy to automatically detect the dtype.
        If ``numpy.floating``, single, double or extended precision input,
        real or complex, keeps its dtype, and any other input, for example
        integer, boolean or half precision, is converted to double.
    ndim : int, optional
        Required number of dimensions of obj. If None, no check is performed.
        If the number of dimensions of obj is less than ndim, additional axes
        are inserted on the right. See examples.
    maxdim : int, optional
        Maximum allowed dimension.  Use ``maxdim`` instead of ``ndim`` when
        inputs are allowed to have ndim 1, 2, ..., or maxdim.
    mindim : int, optional
        Minimum allowed dimension.  Arrays with ndim < mindim will be reshaped
        to have ndim = mindim by adding singleton dimensions on the right.
    shape : tuple of int, optional
        Required shape obj.  If None, no check is performed. Partially
        restricted shapes can be checked using None. See examples.
    order : {'C', 'F'}, optional
        Order of the array
    contiguous : bool, optional
        Ensure that the array's data is contiguous with order ``order``
    optional : bool, optional
        Flag indicating whether None is allowed
    writeable : bool, optional
        Whether to ensure the returned array is writeable
    allow_complex : bool, optional
        Whether complex input is accepted. Default is True. If False, complex
        input whose imaginary part is 0 is converted to the real dtype of the
        same precision, float32 for complex64 and float64 for complex128.
        Other complex input is deprecated: it gives a ``FutureWarning`` and is
        converted as before, and it will raise a ``TypeError`` after
        statsmodels 0.18 is released. Use False for data, for which no
        statistic is defined, and True for values that can be complex, such
        as parameters during complex step differentiation. Complex input is
        checked in the same way whenever ``dtype`` is a real dtype, such as
        the default double, because the conversion drops the imaginary part.

    Returns
    -------
    ndarray
        The converted input, always a base-class ndarray: a subclass such as
        ``np.matrix`` or a masked array is converted, as ``np.asarray`` does,
        and the mask of a masked array is dropped.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Subclasses of ndarray are converted to ndarray. They were returned
       unchanged, so ``np.matrix`` input kept matrix semantics and the mask
       of a masked array was kept.

    .. versionadded:: 0.16.0

       ``dtype=numpy.floating``, which converts integer and boolean input to
       double and keeps the dtype of single and double precision input.

    .. versionadded:: 0.16.0

       ``allow_complex``.

    .. versionchanged:: 0.16.0

       Complex input with a nonzero imaginary part converted to a real
       ``dtype``, including the default double, gives a ``FutureWarning`` and
       will raise a ``TypeError`` after statsmodels 0.18 is released. It was
       converted with NumPy's ``ComplexWarning``, which drops the imaginary
       part. Complex input whose imaginary part is 0 is converted without a
       warning.

    Examples
    --------
    Convert a list or pandas series to an array

    >>> import numpy as np
    >>> import pandas as pd
    >>> from statsmodels.tools._validation import array_like
    >>> x = [0, 1, 2, 3]
    >>> a = array_like(x, 'x', ndim=1)
    >>> a.shape
    (4,)

    >>> a = array_like(pd.Series(x), 'x', ndim=1)
    >>> a.shape
    (4,)

    Convert integer input to double while keeping single precision input

    >>> array_like(np.array([1, 2], dtype=np.int8), 'x', dtype=np.floating).dtype
    dtype('float64')
    >>> array_like(np.array([1, 2], dtype=np.float32), 'x', dtype=np.floating).dtype
    dtype('float32')

    Squeezes singleton dimensions when required

    >>> x = np.array(x).reshape((4, 1))
    >>> a = array_like(x, 'x', ndim=1)
    >>> a.shape
    (4,)

    Right-appends when required size is larger than actual

    >>> x = [0, 1, 2, 3]
    >>> a = array_like(x, 'x', ndim=2)
    >>> a.shape
    (4, 1)

    Check only the first and last dimension of the input

    >>> x = np.arange(4*10*4).reshape((4, 10, 4))
    >>> y = array_like(x, 'x', ndim=3, shape=(4, None, 4))

    Check only the first two dimensions

    >>> z = array_like(x, 'x', ndim=3, shape=(4, 10, None))

    Raises ValueError if constraints are not satisfied

    >>> z = array_like(x, 'x', ndim=2)
    Traceback (most recent call last):
     ...
    ValueError: x is required to have ndim 2 but has ndim 3

    >>> z = array_like(x, 'x', ndim=3, shape=(10, 4, 4))
    Traceback (most recent call last):
     ...
    ValueError: x is required to have shape (10, 4, 4) but has shape (4, 10, 4)

    >>> z = array_like(x, 'x', ndim=3, shape=(None, 4, 4))
    Traceback (most recent call last):
     ...
    ValueError: x is required to have shape (*, 4, 4) but has shape (4, 10, 4)

    """
    if obj is None:
        if optional:
            return None
        raise TypeError(f"{name} must be array_like, not None")
    if (
        type(obj) is np.ndarray
        and obj.dtype == np.double
        and (dtype is np.double or dtype is np.floating)
        and order is None
        and not contiguous
        and (not writeable or obj.flags.writeable)
    ):
        # the most common input needs no check and no conversion
        arr = obj
    else:
        arr = _require_array(
            obj, name, dtype, order, contiguous, writeable, allow_complex
        )
    input_ndim = arr.ndim
    if maxdim is not None:
        if arr.ndim > maxdim:
            msg = f"{name} must have ndim <= {maxdim}"
            raise ValueError(msg)
    if mindim is not None and arr.ndim < mindim:
        arr = np.reshape(arr, arr.shape + (1,) * (mindim - arr.ndim))
    if ndim is not None:
        if arr.ndim > ndim:
            arr = _right_squeeze(arr, stop_dim=ndim)
        elif arr.ndim < ndim:
            arr = np.reshape(arr, arr.shape + (1,) * (ndim - arr.ndim))
        if arr.ndim != ndim:
            msg = "{0} is required to have ndim {1} but has ndim {2}"
            raise ValueError(msg.format(name, ndim, arr.ndim))
    if shape is not None:
        if len(shape) != arr.ndim:
            unit = "dimension" if len(shape) == 1 else "dimensions"
            msg = f"{name} must have {len(shape)} {unit}, but has {input_ndim}"
            raise ValueError(msg)
        for actual, req in zip(arr.shape, shape, strict=True):
            if req is not None and actual != req:
                req_shape = str(shape).replace("None, ", "*, ")
                msg = "{0} is required to have shape {1} but has shape {2}"
                raise ValueError(msg.format(name, req_shape, arr.shape))
    return arr


class PandasWrapper:
    """
    Wrap array_like using the index from the original input, if pandas

    Parameters
    ----------
    pandas_obj : Series or DataFrame
        Object to extract the index from for wrapping

    Notes
    -----
    Raises if ``orig`` is a pandas type but obj and ``orig`` have
    different numbers of elements in axis 0. Also raises if the ndim of obj
    is larger than 2.

    """

    def __init__(self, pandas_obj):
        self._pandas_obj = pandas_obj
        self._is_pandas = isinstance(pandas_obj, (pd.Series, pd.DataFrame))

    def wrap(self, obj, columns=None, append=None, trim_start=0, trim_end=0):
        """
        Wrap array_like using the index from the original input

        Parameters
        ----------
        obj : array_like
            The value to wrap like to a pandas Series or DataFrame.
        columns : str or list of str, optional
            Column names or series name, if obj is 1d.
        append : str, optional
            String to append to the columns to create a new column name.
        trim_start : int, optional
            The number of observations to drop from the start of the index, so
            that the index applied is index[trim_start:].
        trim_end : int, optional
            The number of observations to drop from the end of the index , so
            that the index applied is index[:nobs - trim_end].

        Returns
        -------
        Series, DataFrame or ndarray
            A pandas Series or DataFrame, depending on the shape of obj, if
            the object used to create the wrapper was pandas. Otherwise,
            returns `obj` converted to an ndarray, unchanged.

        """
        obj = np.asarray(obj)
        if not self._is_pandas:
            return obj

        if obj.shape[0] + trim_start + trim_end != self._pandas_obj.shape[0]:
            raise ValueError(
                "obj must have the same number of elements in axis 0 as orig"
            )
        index = self._pandas_obj.index
        index = index[trim_start : index.shape[0] - trim_end]
        if obj.ndim == 1:
            if columns is None:
                name = getattr(self._pandas_obj, "name", None)
            elif isinstance(columns, str):
                name = columns
            else:
                name = columns[0]
            if append is not None:
                name = append if name is None else f"{name}_{append}"

            return pd.Series(obj, name=name, index=index)
        elif obj.ndim == 2:
            if columns is None:
                columns = getattr(self._pandas_obj, "columns", None)
            if append is not None:
                columns = [append if c is None else f"{c}_{append}" for c in columns]
            return pd.DataFrame(obj, columns=columns, index=index)
        else:
            raise ValueError("Can only wrap 1 or 2-d array_like")


def is_bool_like(value: Any, strict: bool = False) -> bool:
    """
    Check whether a value is a scalar bool

    Parameters
    ----------
    value : object
        Value to check.
    strict : bool, optional
        If True, only ``bool`` and ``np.bool_`` are bools. If False, the
        integers 0 and 1 (any integer accepted by
        ``is_int_like(value, strict=True)``) are also bools.

    Returns
    -------
    bool
        True if `value` is a scalar bool.

    See Also
    --------
    bool_like
        Convert a value to a bool, raising if it is not bool-like.
    is_int_like
        Check whether a value is a scalar integer.

    Notes
    -----
    A 0-d array is treated as the scalar it holds; any other array, a Series
    and a list are not bools, even if they hold a single value. Strings,
    floats and None are never bools, although Python converts them to one.

    Use this function to dispatch on a parameter that can be a bool or
    something else, such as ``dynamic : bool, int, str or datetime``. Test
    it with ``strict=True`` before :func:`is_int_like`, which rejects bools.

    .. versionadded:: 0.16.0

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.tools._validation import is_bool_like
    >>> is_bool_like(True), is_bool_like(np.False_), is_bool_like(1)
    (True, True, True)
    >>> is_bool_like(1, strict=True), is_bool_like("False"), is_bool_like(2)
    (False, False, False)
    """
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value[()]
    if isinstance(value, (bool, np.bool_)):
        return True
    return not strict and is_int_like(value, strict=True) and int(value) in (0, 1)


@overload
def bool_like(
    value: Any,
    name: str,
    optional: Literal[False] = ...,
    strict: bool = ...,
    *,
    stacklevel: int | None = ...,
) -> bool: ...
@overload
def bool_like(
    value: Any,
    name: str,
    optional: bool,
    strict: bool = ...,
    *,
    stacklevel: int | None = ...,
) -> bool | None: ...
def bool_like(
    value: Any,
    name: str,
    optional: bool = False,
    strict: bool = False,
    *,
    stacklevel: int | None = None,
) -> bool | None:
    """
    Convert to bool or raise if not bool_like

    Parameters
    ----------
    value : object
        Value to verify.
    name : str
        Variable name for exceptions.
    optional : bool, optional
        Flag indicating whether None is allowed.
    strict : bool, optional
        If True, only ``bool`` and ``np.bool_`` are accepted. If False, the
        integers 0 and 1 are also accepted.
    stacklevel : int or None, optional
        Keyword only. The stack level of the ``FutureWarning``, as in
        :func:`warnings.warn`. The default, None, points at the first caller
        outside statsmodels, so that users see their own line.

    Returns
    -------
    converted : bool
        Value converted to a bool.

    Raises
    ------
    TypeError
        If `value` is not bool-like according to :func:`is_bool_like`.

    Warns
    -----
    FutureWarning
        If `strict` is False and `value` is anything else that Python can
        convert to a bool, such as a string (``"False"`` is True), a float,
        an integer other than 0 or 1, a list, None, or a container holding a
        single value. These are converted as before for now and will raise a
        ``TypeError`` in statsmodels 0.18.

    See Also
    --------
    is_bool_like
        The rule that decides what is bool-like.

    Notes
    -----
    .. versionchanged:: 0.16.0

       With ``strict=True``, ``np.bool_`` and 0-d boolean arrays are
       accepted. Values that are only convertible to a bool are deprecated.
       The keyword ``stacklevel`` was added.
    """
    if optional and value is None:
        return None
    if is_bool_like(value, strict=strict):
        return bool(value)
    extra_text = " or None" if optional else ""
    if not strict:
        legacy = value
        if hasattr(legacy, "squeeze") and callable(legacy.squeeze):
            legacy = legacy.squeeze()
        try:
            legacy = bool(legacy)
        except Exception as exc:
            raise TypeError(
                f"{name} must be a bool (True or False, a NumPy bool, or the "
                f"integer 0 or 1){extra_text}"
            ) from exc
        if stacklevel is None:
            stacklevel = _stacklevel_outside_statsmodels()
        warnings.warn(
            f"Passing {name} of type {type(value).__name__} is deprecated and "
            f"will raise a TypeError in statsmodels 0.18. Pass {name}={legacy} "
            "as a bool instead.",
            FutureWarning,
            stacklevel=stacklevel,
        )
        return legacy
    raise TypeError(f"{name} must be a bool (True, False or a NumPy bool){extra_text}")


def is_int_like(value: Any, strict: bool = False) -> bool:
    """
    Check whether a value is a scalar integer

    Parameters
    ----------
    value : object
        Value to check.
    strict : bool, optional
        If True, only integer types are integers. If False, a finite
        ``float`` or ``np.floating`` with an integral value, such as ``3.0``,
        is also an integer.

    Returns
    -------
    bool
        True if `value` is a scalar integer.

    See Also
    --------
    int_like
        Convert a value to an int, raising if it is not integer-like.

    Notes
    -----
    An integer is any object that supports ``__index__`` (``int``, NumPy
    integers, ``IntEnum`` members and the integer scalars of other array
    libraries), except ``bool``, ``np.bool_`` and ``np.timedelta64``, which
    are never integers. A 0-d array is treated as the scalar it holds; any
    other array, a Series and a list are not integers, even if they hold a
    single value.

    Use this function to dispatch on a parameter that can be an integer or
    something else, such as ``lags : int or str``. Test for the other types
    first when they are unambiguous, for example ``isinstance(lags, str)``.

    .. versionadded:: 0.16.0

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.tools._validation import is_int_like
    >>> is_int_like(np.int64(3)), is_int_like(3.0), is_int_like(3.0, strict=True)
    (True, True, False)
    >>> is_int_like(True), is_int_like(np.array([3])), is_int_like("3")
    (False, False, False)
    """
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value[()]
    if isinstance(value, (bool, np.bool_, np.timedelta64)):
        return False
    if isinstance(value, (float, np.floating)):
        return not strict and math.isfinite(value) and float(value).is_integer()
    if isinstance(value, (int, np.integer)):
        return True
    try:
        operator.index(value)
    except TypeError:
        return False
    return True


def _legacy_int_like(
    value: Any, strict: bool, bool_deprecated: bool | Literal["numpy"]
) -> int | None:
    """
    Apply the rules int_like used before 0.16.0 to a value is_int_like rejects

    They accepted a container holding a single value (a size-1 ndarray,
    Series or DataFrame) and, unless strict, any number that equals its floor,
    such as ``Decimal("3")``. Bools are rejected unless `bool_deprecated`, see
    :func:`int_like`, allows them. Returns None if the value is rejected.
    """
    if hasattr(value, "squeeze") and callable(value.squeeze):
        value = value.squeeze()
    kind = getattr(getattr(value, "dtype", None), "kind", None)
    if kind in ("m", "M"):
        return None
    if isinstance(value, bool) or kind == "b":
        # the rules before 0.16.0 rejected bool, but took np.bool_
        if not bool_deprecated or (
            bool_deprecated == "numpy" and isinstance(value, bool)
        ):
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            # a boolean container with more than one value
            return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if not strict:
        try:
            if value == (value // 1):
                return int(value)
        except Exception:
            pass
    return None


@overload
def int_like(
    value: Any,
    name: str,
    optional: Literal[False] = ...,
    strict: bool = ...,
    *,
    bool_deprecated: bool | Literal["numpy"] = ...,
    stacklevel: int | None = ...,
) -> int: ...
@overload
def int_like(
    value: Any,
    name: str,
    optional: bool,
    strict: bool = ...,
    *,
    bool_deprecated: bool | Literal["numpy"] = ...,
    stacklevel: int | None = ...,
) -> int | None: ...
def int_like(
    value: Any,
    name: str,
    optional: bool = False,
    strict: bool = False,
    *,
    bool_deprecated: bool | Literal["numpy"] = False,
    stacklevel: int | None = None,
) -> int | None:
    """
    Convert to int or raise if not int_like

    Parameters
    ----------
    value : object
        Value to verify.
    name : str
        Variable name for exceptions.
    optional : bool, optional
        Flag indicating whether None is allowed.
    strict : bool, optional
        If True, only integer types are accepted. If False, a finite float
        with an integral value, such as ``3.0``, is also accepted.
    bool_deprecated : {False, True, "numpy"}, optional
        Keyword only. If False, a bool raises a ``TypeError``. If True, a bool,
        including ``np.bool_`` and a container that holds a single bool, gives
        a ``FutureWarning`` and is used as 1 or 0. "numpy" does the same for
        NumPy bools and containers, but raises for a ``bool``. Only pass True
        or "numpy" where statsmodels 0.15 accepted such a bool and gave the
        right result.
    stacklevel : int or None, optional
        Keyword only. The stack level of the ``FutureWarning``, as in
        :func:`warnings.warn`. The default, None, points at the first caller
        outside statsmodels, so that users see their own line.

    Returns
    -------
    converted : int
        Value converted to an int.

    Raises
    ------
    TypeError
        If `value` is not integer-like according to :func:`is_int_like`.

    Warns
    -----
    FutureWarning
        If `value` is a container holding a single integer-like value (a
        size-1 ndarray, Series or DataFrame), unless `strict` a number such as
        ``Decimal("3")`` that :func:`is_int_like` rejects, or a bool that
        `bool_deprecated` allows. These are accepted for now and will raise a
        ``TypeError`` in statsmodels 0.18.

    See Also
    --------
    is_int_like
        The rule that decides what is integer-like.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Objects that support ``__index__`` are accepted. ``np.bool_`` and
       boolean containers are rejected, as ``bool`` always was, unless
       `bool_deprecated` allows them. Containers that hold a single value are
       deprecated. The keywords ``bool_deprecated`` and ``stacklevel`` were
       added.
    """
    if optional and value is None:
        return None
    if is_int_like(value, strict=strict):
        return int(value)
    legacy = _legacy_int_like(value, strict, bool_deprecated)
    if legacy is not None:
        if stacklevel is None:
            stacklevel = _stacklevel_outside_statsmodels()
        warnings.warn(
            f"Passing {name} of type {type(value).__name__} is deprecated and "
            f"will raise a TypeError in statsmodels 0.18. Pass {name}={legacy} "
            "as an int instead.",
            FutureWarning,
            stacklevel=stacklevel,
        )
        return legacy
    extra_text = " or None" if optional else ""
    if strict:
        accepted = "an int or a NumPy integer, but not a bool or a float"
    else:
        accepted = (
            "an int, a NumPy integer or a float with an integral value, "
            "but not a bool"
        )
    raise TypeError(f"{name} must be integer_like ({accepted}){extra_text}")


def required_int_like(value: Any, name: str, strict: bool = False) -> int:
    """
    Convert to int or raise if not int_like, requiring a value (not optional)

    .. deprecated:: 0.16.0

       ``required_int_like`` is deprecated and will be removed after
       statsmodels 0.18 is released. Use :func:`int_like`, which is typed to
       return an ``int`` unless ``optional=True``.

    Parameters
    ----------
    value : object
        Value to verify.
    name : str
        Variable name for exceptions.
    strict : bool, optional
        If True, only integer types are accepted. If False, a finite float
        with an integral value, such as ``3.0``, is also accepted.

    Returns
    -------
    converted : int
        Value converted to an int.

    See Also
    --------
    int_like
        The same conversion, with None allowed if ``optional=True``.
    """
    warnings.warn(
        "required_int_like is deprecated and will be removed after statsmodels "
        "0.18 is released. Use int_like, which is typed to return an int "
        "unless optional=True.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    return int_like(value, name, optional=False, strict=strict)


def is_float_like(value: Any, strict: bool = False) -> bool:
    """
    Check whether a value is a scalar real number

    Parameters
    ----------
    value : object
        Value to check.
    strict : bool, optional
        If True, only ``float``, NumPy floating types and the integers
        accepted by ``is_int_like(value, strict=True)`` are real numbers. If
        False, any other instance of :class:`numbers.Real`, such as a
        :class:`fractions.Fraction`, is also a real number.

    Returns
    -------
    bool
        True if `value` is a scalar real number.

    See Also
    --------
    float_like
        Convert a value to a float, raising if it is not float-like.
    is_int_like
        Check whether a value is a scalar integer.

    Notes
    -----
    ``bool``, ``np.bool_`` and ``np.timedelta64`` are never real numbers,
    and neither is a complex number, even with a zero imaginary part. NaN
    and infinity are real numbers. A 0-d array is treated as the scalar it
    holds; any other array, a Series and a list are not real numbers, even
    if they hold a single value.

    Use this function to dispatch on a parameter that can be a number or
    something else, such as ``scale : float or str``.

    .. versionadded:: 0.16.0

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.tools._validation import is_float_like
    >>> is_float_like(0.5), is_float_like(np.int64(3)), is_float_like(np.nan)
    (True, True, True)
    >>> is_float_like(True), is_float_like(1 + 0j), is_float_like(np.array([0.5]))
    (False, False, False)
    """
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value[()]
    if isinstance(value, (bool, np.bool_, np.timedelta64)):
        return False
    if isinstance(value, (float, np.floating)) or is_int_like(value, strict=True):
        return True
    return not strict and isinstance(value, numbers.Real)


def _legacy_float_like(value: Any, strict: bool) -> float | None:
    """
    Apply the rules float_like used before 0.16.0 to a value is_float_like rejects

    They accepted a container holding a single value (a size-1 ndarray,
    Series or DataFrame) and, unless strict, a complex number with a zero
    imaginary part. Bools are rejected here too: accepting ``np.bool_`` and
    boolean containers was a bug, not a deprecated feature. Returns None if
    the old rules reject the value as well.
    """
    if hasattr(value, "squeeze") and callable(value.squeeze):
        value = value.squeeze()
    kind = getattr(getattr(value, "dtype", None), "kind", None)
    if isinstance(value, bool) or kind in ("b", "m", "M"):
        return None
    is_complex = isinstance(value, (complex, np.complexfloating)) or kind == "c"
    if isinstance(value, (int, np.integer, float, np.floating)):
        return float(value)
    if strict:
        return None
    if is_complex:
        return float(np.real(value)) if np.imag(value) == 0 else None
    try:
        return float(value / 1.0)
    except Exception:
        return None


@overload
def float_like(
    value: Any,
    name: str,
    optional: Literal[False] = ...,
    strict: bool = ...,
    *,
    stacklevel: int | None = ...,
) -> float: ...
@overload
def float_like(
    value: Any,
    name: str,
    optional: bool,
    strict: bool = ...,
    *,
    stacklevel: int | None = ...,
) -> float | None: ...
def float_like(
    value: Any,
    name: str,
    optional: bool = False,
    strict: bool = False,
    *,
    stacklevel: int | None = None,
) -> float | None:
    """
    Convert to float or raise if not float_like

    Parameters
    ----------
    value : object
        Value to verify.
    name : str
        Variable name for exceptions.
    optional : bool, optional
        Flag indicating whether None is allowed.
    strict : bool, optional
        If True, only ``float``, ``int`` and NumPy real types are accepted.
        If False, any other instance of :class:`numbers.Real`, such as a
        :class:`fractions.Fraction`, is also accepted.
    stacklevel : int or None, optional
        Keyword only. The stack level of the ``FutureWarning``, as in
        :func:`warnings.warn`. The default, None, points at the first caller
        outside statsmodels, so that users see their own line.

    Returns
    -------
    converted : float
        Value converted to a float.

    Raises
    ------
    TypeError
        If `value` is not float-like according to :func:`is_float_like`.

    Warns
    -----
    FutureWarning
        If `value` is a container holding a single real number (a size-1
        ndarray, Series or DataFrame) or, unless `strict`, a complex number
        with a zero imaginary part. These are accepted for now and will raise
        a ``TypeError`` in statsmodels 0.18.

    See Also
    --------
    is_float_like
        The rule that decides what is float-like.

    Notes
    -----
    .. versionchanged:: 0.16.0

       ``np.bool_``, ``np.timedelta64`` and boolean arrays and Series are
       rejected, as ``bool`` always was. Containers that hold a single value
       and complex numbers with a zero imaginary part are deprecated.
       The keyword ``stacklevel`` was added.
    """
    if optional and value is None:
        return None
    if is_float_like(value, strict=strict):
        return float(value)
    legacy = _legacy_float_like(value, strict)
    if legacy is not None:
        if stacklevel is None:
            stacklevel = _stacklevel_outside_statsmodels()
        warnings.warn(
            f"Passing {name} of type {type(value).__name__} is deprecated and "
            f"will raise a TypeError in statsmodels 0.18. Pass {name}={legacy} "
            "as a float instead.",
            FutureWarning,
            stacklevel=stacklevel,
        )
        return legacy
    extra_text = " or None" if optional else ""
    if strict:
        accepted = "a float, an int or a NumPy real number"
    else:
        accepted = "a real number such as a float, an int or a NumPy real number"
    raise TypeError(
        f"{name} must be float_like ({accepted}, but not a bool or a complex "
        f"number){extra_text}"
    )


@overload
def string_like(
    value: Any,
    name: str,
    optional: Literal[False] = ...,
    options: Sequence[str] | None = ...,
    lower: bool = ...,
    deprecated: Mapping[str, str] | None = ...,
    removed_after: str | None = ...,
) -> str: ...
@overload
def string_like(
    value: Any,
    name: str,
    optional: bool,
    options: Sequence[str] | None = ...,
    lower: bool = ...,
    deprecated: Mapping[str, str] | None = ...,
    removed_after: str | None = ...,
) -> str | None: ...
def string_like(
    value: Any,
    name: str,
    optional: bool = False,
    options: Sequence[str] | None = None,
    lower: bool = True,
    deprecated: Mapping[str, str] | None = None,
    removed_after: str | None = None,
) -> str | None:
    """
    Check if object is string-like and raise if not

    Parameters
    ----------
    value : object
        Value to verify.
    name : str
        Variable name for exceptions.
    optional : bool, optional
        Flag indicating whether None is allowed.
    options : sequence of str, optional
        Allowed values for input parameter `value`.
    lower : bool, optional
        Convert all case-based characters in `value` into lowercase.
    deprecated : dict of str to str, optional
        Mapping from a deprecated, undocumented spelling of an option to
        the documented value in `options` it stands for. A `value`
        matching one of these deprecated spellings is still accepted and
        normalized to its replacement, but raises a ``FutureWarning``.
        Ignored if `options` is None.
    removed_after : str, optional
        statsmodels version after which the spellings in `deprecated` will
        stop being accepted, e.g. ``"0.16"``. Included in the
        ``FutureWarning`` message when `deprecated` triggers. Ignored if
        `deprecated` is None; if `deprecated` is set but `removed_after` is
        not, the message says only that the alias will be removed "in a
        future version".

    Returns
    -------
    str
        The validated input, normalized to its replacement in `options`
        if it matched a key of `deprecated`.

    Raises
    ------
    TypeError
        If the value is not a string or None when optional is True.
    ValueError
        If the input is not in ``options`` (or a key of ``deprecated``,
        if provided) when ``options`` is set.

    """
    if optional and value is None:
        return None
    if not isinstance(value, str):
        extra_text = " or None" if optional else ""
        raise TypeError(f"{name} must be a string{extra_text}")
    if lower:
        value = value.lower()
    all_options = options
    if options is not None and deprecated is not None:
        all_options = tuple(options) + tuple(deprecated)
    if all_options is not None and value not in all_options:
        extra_text = "If not None, " if optional else ""
        options_text = "'" + "', '".join(all_options) + "'"
        msg = f"{extra_text}{name} must be one of: {options_text}"
        raise ValueError(msg)
    if deprecated is not None and value in deprecated:
        replacement = deprecated[value]
        if removed_after is not None:
            removal_text = (
                f"and will be removed after statsmodels {removed_after} "
                "is released."
            )
        else:
            removal_text = "and will be removed in a future version."
        warnings.warn(
            f"{name}={value!r} is a deprecated alias for {name}={replacement!r} "
            f"{removal_text}",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        value = replacement
    return value


def dict_like(value, name, optional=False, strict=True):
    """
    Check if dict_like (dict, Mapping) or raise if not

    Parameters
    ----------
    value : object
        Value to verify
    name : str
        Variable name for exceptions
    optional : bool, optional
        Flag indicating whether None is allowed
    strict : bool, optional
        If True, then only allow dict. If False, allow any Mapping-like object.

    Returns
    -------
    converted : dict or Mapping
        value

    """
    if optional and value is None:
        return None
    if not isinstance(value, Mapping) or (strict and not (isinstance(value, dict))):
        extra_text = "If not None, " if optional else ""
        strict_text = "" if strict else " or dict_like (i.e., a Mapping)"
        msg = f"{extra_text}{name} must be a dict{strict_text}"
        raise TypeError(msg)
    return value
